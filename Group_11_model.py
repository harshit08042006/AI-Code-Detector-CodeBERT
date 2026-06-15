import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["ACCELERATE_USE_CPU"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import multiprocessing
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, TrainingArguments, Trainer
from datasets import load_dataset, load_from_disk, DatasetDict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tree_sitter import Parser
from tree_sitter_languages import get_language
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
torch.set_num_threads(1)
torch.backends.cudnn.benchmark = True

DATA_PATH = "processed_dataset"

def contrastive_loss(embeddings, labels, temperature=0.5):
    embeddings = F.normalize(embeddings, dim=1)
    sim = torch.matmul(embeddings, embeddings.T)

    labels = labels.unsqueeze(1)
    mask = (labels == labels.T).float()

    logits_mask = torch.ones_like(mask) - torch.eye(mask.size(0)).to(mask.device)

    sim = sim / temperature
    exp_sim = torch.exp(sim) * logits_mask

    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-9)
    mean_log_prob_pos = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-9)

    return -mean_log_prob_pos.mean()


def preprocess_and_save():
    dataset = load_dataset("DaniilOr/CoDET-M4")

    split1 = dataset["train"].train_test_split(test_size=0.2, seed=42)
    split2 = split1["test"].train_test_split(test_size=0.5, seed=42)
    dataset["train"] = split1["train"]
    dataset["validation"] = split2["train"]

    label_map = {"human": 0, "ai": 1}
    labelCol = next(c for c in dataset["train"].column_names if c in ["label","target"])

    if labelCol != "label":
        dataset = dataset.rename_column(labelCol, "label")

    dataset = dataset.map(lambda x: {"label": label_map[str(x["label"]).lower()]}, num_proc=4)

    def add_features(x):
        f = x.get("features", {})
        x["style_features"] = [
            f.get("avgFunctionLength",0),
            f.get("avgIdentifierLength",0),
            f.get("avgLineLength",0),
            f.get("emptyLinesDensity",0),
            f.get("functionDefinitionDensity",0),
            f.get("maintainabilityIndex",0),
            f.get("maxDecisionTokens",0),
            f.get("whiteSpaceRatio",0),
        ]
        return x

    dataset = dataset.map(add_features, num_proc=4)


    lang_map = {"python":"python","java":"java","cpp":"cpp","c++":"cpp"}

    def get_parser(lang):
        try:
            parser = Parser()
            parser.set_language(get_language(lang))
            return parser
        except:
            return None

    def extract_ast(code, lang):
        parser = get_parser(lang)

        if parser is None:
            print(f"AST parser not available for language: {lang}")
            return [0]*8, 1 

        try:
            tree = parser.parse(bytes(code, "utf8"))
            root = tree.root_node
        except:
            return [0]*8, 1

        stats = [0]*8

        def traverse(node, depth=0):
            stats[0]+=1
            stats[1]=max(stats[1],depth)
            t=node.type
            if "if" in t: stats[2]+=1
            if "for" in t or "while" in t: stats[3]+=1
            if "call" in t: stats[4]+=1
            if "assign" in t: stats[5]+=1
            if "return" in t: stats[6]+=1
            if "try" in t: stats[7]+=1
            for c in node.children:
                traverse(c, depth+1)

        traverse(root)
        return stats, 0 
    codeCol = next(c for c in dataset["train"].column_names if c in ["cleaned_code","code","text"])

    def add_ast(x):
        lang = lang_map.get(x.get("language","").lower(), None)

        if lang:
            features, error = extract_ast(x[codeCol], lang)
        else:
            features, error = [0]*8, 1

        x["ast_features"] = features
        x["ast_error"] = error
        return x

    dataset = dataset.map(add_ast, num_proc=4)

    train_errors = sum(dataset["train"]["ast_error"])
    train_total = len(dataset["train"])


    dataset = dataset.map(lambda x: {"all_features": x["style_features"]+x["ast_features"]}, num_proc=4)

    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base",force_download=True)

    def tokenize(x):
        return tokenizer(x[codeCol], truncation=True, padding="max_length", max_length=128)

    dataset = dataset.map(tokenize, batched=True, num_proc=4)

    dataset = dataset.remove_columns(
        [c for c in dataset["train"].column_names if c not in ["input_ids","attention_mask","label","all_features"]]
    )

    dataset.set_format(type="torch")
    dataset.save_to_disk(DATA_PATH)


def load_data():
    if os.path.exists(DATA_PATH):
        print("⚡ Loading cached dataset...")
        return load_from_disk(DATA_PATH)
    else:
        preprocess_and_save()
        return load_from_disk(DATA_PATH)

class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = AutoModel.from_pretrained("microsoft/codebert-base",force_download=True)
        self.feature_proj = nn.Linear(16,128)

        self.classifier = nn.Sequential(
            nn.Linear(self.encoder.config.hidden_size+128,768),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(768,256),
            nn.ReLU(),
            nn.Linear(256,2)
        )

    def forward(self, input_ids, attention_mask, all_features, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:,0,:]

        feat = self.feature_proj(all_features.float())
        combined = torch.cat([cls,feat],dim=1)

        logits = self.classifier(combined)

        loss=None
        if labels is not None:
            ce = nn.CrossEntropyLoss()(logits,labels)
            ctr = contrastive_loss(cls, labels)
            loss = ce + 0.05 * ctr

        return {"loss":loss,"logits":logits}

def evaluate_on_test(model, test_dataset, test_df_raw, device, batch_size=8):
    
    def collate(batch):
        result = {
            "input_ids": torch.stack([torch.tensor(f["input_ids"]) if not isinstance(f["input_ids"], torch.Tensor) else f["input_ids"] for f in batch]),
            "attention_mask": torch.stack([torch.tensor(f["attention_mask"]) if not isinstance(f["attention_mask"], torch.Tensor) else f["attention_mask"] for f in batch]),
            "labels": torch.tensor([f["label"] for f in batch]),
            "all_features": torch.stack([torch.tensor(f["all_features"], dtype=torch.float32) if not isinstance(f["all_features"], torch.Tensor) else f["all_features"].float() for f in batch]),
        }
        
        return result
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        collate_fn=collate,
        shuffle=False
    )
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Inference")):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            all_features = batch["all_features"].to(device)
            labels = batch["labels"].to(device)
            
            outputs = model(input_ids, attention_mask, all_features)
            logits = outputs["logits"]
            preds = logits.argmax(dim=1).cpu().numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels)


def compute_metrics(preds, labels):
    p, r, f, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    acc = accuracy_score(labels, preds)
    return p, r, f, acc


def create_results_dataframe(preds, labels, test_df_raw):
    df = pd.DataFrame({
        "prediction": preds,
        "label": labels,
        "language": test_df_raw['language'].values,
        "source": test_df_raw['source'].values
    })
    return df


def generate_overall_results(df):
    preds = df["prediction"].values
    labels = df["label"].values
    
    p, r, f, acc = compute_metrics(preds, labels)
    
    results = {
        "Model": "Our Model",
        "Precision (P)": p * 100,
        "Recall (R)": r * 100,
        "F1-score (F)": f * 100,
        "Accuracy (A)": acc * 100,
    }
    
    return pd.DataFrame([results])


def generate_language_wise_results(df):
    results = []
    
    source_map = {'cf': 'CodeForces', 'lc': 'LeetCode', 'gh': 'GitHub'}
    
    languages = sorted(df["language"].unique())
    
    for lang in languages:
        subset = df[df["language"] == lang]
        
        if len(subset) > 0:
            preds = subset["prediction"].values
            labels = subset["label"].values
            
            p, r, f, acc = compute_metrics(preds, labels)
            lang_display = lang.upper() if lang else "Unknown"
            
            results.append({
                "Language": lang_display,
                "Precision (P)": p * 100,
                "Recall (R)": r * 100,
                "F1-score (F)": f * 100,
                "Accuracy (A)": acc * 100,
            })
    
    return pd.DataFrame(results)
def generate_source_wise_results(df):
    results = []
    
    source_map = {'cf': 'CodeForces', 'lc': 'LeetCode', 'gh': 'GitHub'}
    
    sources = df["source"].unique()
    
    for source in sorted(sources):
        subset = df[df["source"] == source]
        
        if len(subset) > 0:
            preds = subset["prediction"].values
            labels = subset["label"].values
            
            p, r, f, acc = compute_metrics(preds, labels)
            
            # Use mapping for display name
            source_display = source_map.get(source, source) if source else "Unknown"
            
            results.append({
                "Source": source_display,
                "Precision (P)": p * 100,
                "Recall (R)": r * 100,
                "F1-score (F)": f * 100,
                "Accuracy (A)": acc * 100,
            })
    
    return pd.DataFrame(results)

def main():
    dataset = load_data()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridModel().to(device)
    def metrics(eval_pred):
        logits, labels = eval_pred
        preds = logits.argmax(axis=1)
        p,r,f,_ = precision_recall_fscore_support(labels,preds,average="binary")
        acc = accuracy_score(labels,preds)
        return {"accuracy":acc,"f1":f,"precision":p,"recall":r}

    args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,  
        num_train_epochs=4,
        learning_rate=2e-5,
        bf16=True,
        fp16=False,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        logging_dir="./logs",
        logging_strategy="steps",
        logging_steps=100,
        report_to="none"
    )
    def collate(batch):
        return {
            "input_ids": torch.stack([x["input_ids"] for x in batch]),
            "attention_mask": torch.stack([x["attention_mask"] for x in batch]),
            "labels": torch.tensor([x["label"] for x in batch]),
            "all_features": torch.stack([x["all_features"].clone().detach().float() for x in batch])
        }

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        data_collator=collate,
        compute_metrics=metrics
    )

    trainer.train()
    trainer.save_model("./final_model")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base",force_download=True)
    tokenizer.save_pretrained("./final_model")
    metrics_eval = trainer.evaluate()
    with open("results_metrics.json", "w") as f:
        json.dump(metrics_eval, f, indent=4)
    

    print("\n" + "="*80)
    print("EVALUATING ON TEST SET")
    print("="*80)
    
    dataset_raw = load_dataset("DaniilOr/CoDET-M4")
    
    split1 = dataset_raw["train"].train_test_split(test_size=0.2, seed=42)
    split2 = split1["test"].train_test_split(test_size=0.5, seed=42)
    
    test_raw = split2["test"]
    test_df_raw = test_raw.to_pandas()
    
    print(f"Test dataset size: {len(test_df_raw)}")
    print(f"Languages: {test_df_raw['language'].unique()}")
    print(f"Sources: {test_df_raw['source'].unique()}")

    test_path = os.path.join(DATA_PATH, "test_with_metadata")
    
    if os.path.exists(test_path):
        test_dataset = load_from_disk(test_path)
    else:
        label_map = {"human": 0, "ai": 1}
        labelCol = next(c for c in test_raw.column_names if c in ["label","target"])
        
        if labelCol != "label":
            test_full = test_raw.rename_column(labelCol, "label")
        else:
            test_full = test_raw
        
        test_full = test_full.map(lambda x: {"label": label_map[str(x["label"]).lower()]})
        
        def add_features(x):
            f = x.get("features", {})
            x["style_features"] = [
                f.get("avgFunctionLength",0),
                f.get("avgIdentifierLength",0),
                f.get("avgLineLength",0),
                f.get("emptyLinesDensity",0),
                f.get("functionDefinitionDensity",0),
                f.get("maintainabilityIndex",0),
                f.get("maxDecisionTokens",0),
                f.get("whiteSpaceRatio",0),
            ]
            return x
        
        test_full = test_full.map(add_features)
        
        lang_map = {"python":"python","java":"java","cpp":"cpp","c++":"cpp"}
        
        def get_parser(lang):
            try:
                parser = Parser()
                parser.set_language(get_language(lang))
                return parser
            except:
                return None
        
        def extract_ast(code, lang):
            parser = get_parser(lang)
            if parser is None:
                return [0]*8, 1
            try:
                tree = parser.parse(bytes(code, "utf8"))
                root = tree.root_node
            except:
                return [0]*8, 1
            
            stats = [0]*8
            def traverse(node, depth=0):
                stats[0]+=1
                stats[1]=max(stats[1],depth)
                t=node.type
                if "if" in t: stats[2]+=1
                if "for" in t or "while" in t: stats[3]+=1
                if "call" in t: stats[4]+=1
                if "assign" in t: stats[5]+=1
                if "return" in t: stats[6]+=1
                if "try" in t: stats[7]+=1
                for c in node.children:
                    traverse(c, depth+1)
            traverse(root)
            return stats, 0
        
        codeCol = next(c for c in test_full.column_names if c in ["cleaned_code","code","text"])
        
        def add_ast(x):
            lang = lang_map.get(x.get("language","").lower(), None)
            if lang:
                features, error = extract_ast(x[codeCol], lang)
            else:
                features, error = [0]*8, 1
            x["ast_features"] = features
            x["ast_error"] = error
            return x
        
        test_full = test_full.map(add_ast)
        test_full = test_full.map(lambda x: {"all_features": x["style_features"]+x["ast_features"]})
        
        tokenizer = AutoTokenizer.from_pretrained("microsoft/codebert-base", force_download=True)
        
        def tokenize(x):
            return tokenizer(x[codeCol], truncation=True, padding="max_length", max_length=128)
        
        test_full = test_full.map(tokenize, batched=True)
        test_full.set_format(type="torch", columns=["input_ids", "attention_mask", "label", "all_features"])
        
        os.makedirs(test_path, exist_ok=True)
        test_full.save_to_disk(test_path)
        test_dataset = test_full
    
    preds, labels = evaluate_on_test(model, test_dataset, test_df_raw, device)
    df = create_results_dataframe(preds, labels, test_df_raw)
    print("\n" + "="*80)
    print("TABLE 1: OVERALL BINARY CLASSIFICATION RESULTS")
    print("="*80)
    overall_results = generate_overall_results(df)
    print(overall_results.to_string(index=False))
    print("\n" + "="*80)
    print("TABLE 2: LANGUAGE-WISE RESULTS")
    print("="*80)
    language_results = generate_language_wise_results(df)
    print(language_results.to_string(index=False))
    print("\n" + "="*80)
    print("TABLE 3: SOURCE-WISE RESULTS")
    print("="*80)
    source_results = generate_source_wise_results(df)
    print(source_results.to_string(index=False))
    results_all = {
        "overall": overall_results.to_dict(orient="records"),
        "language_wise": language_results.to_dict(orient="records"),
        "source_wise": source_results.to_dict(orient="records"),
        "total_test_samples": len(df),
        "test_size_breakdown": {
            "languages": df.groupby("language").size().to_dict(),
            "sources": df.groupby("source").size().to_dict(),
        }
    }
    with open("evaluation_results_test.json", "w") as f:
        json.dump(results_all, f, indent=4)
    overall_results.to_csv("table_1_overall.csv", index=False)
    language_results.to_csv("table_2_language_wise.csv", index=False)
    source_results.to_csv("table_3_source_wise.csv", index=False)
    print("   - table_1_overall.csv")
    print("   - table_2_language_wise.csv")
    print("   - table_3_source_wise.csv")
    df.to_csv("predictions_detailed.csv", index=False)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("fork", force=True)  
    main()