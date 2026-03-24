from pathlib import Path
from datasets import load_dataset

OUT_DIR = Path("data/raw/visual_counterfact_hf")

def main():
    ds = load_dataset("mgolov/Visual-Counterfact")
    OUT_DIR.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(OUT_DIR))
    print(f"Saved to {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()