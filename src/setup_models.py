"""Build every model a fresh clone needs, in the order that reproduces the shipped system exactly.

    python -m src.setup_models

models/ is not in Git. Order matters:
  1. CoLI language-ID model (models/lid_coli.pkl)      - the classical normaliser uses it
  2. Transformer LID head   (models/lid_transformer.pkl) - trained on tags from step 1
  3. Transformer NER head   (models/ner_transformer.pkl)
  4. Department/urgency classifiers, both tracks          - on src/config.py:default_train_file()
  5. Complaint-vs-discussion filter                       - retrained only if private data/real/ exists;
                                                            otherwise the shipped copy is used (identical)
"""

from __future__ import annotations

from src.config import DATA_DIR, default_train_file


def main() -> None:
    from src.eval_coli import main as build_lid_coli
    from src.extract.eval_extract import run_eval as build_ner
    from src.normalise import classical
    from src.normalise.eval_norm import run_eval as build_lid_head

    print("[1/5] CoLI language-ID model")
    build_lid_coli(str(DATA_DIR / "coli_kanglish"))
    classical._LID_MODEL, classical._LID_TRIED = None, False   # reload the new model
    print("[2/5] Transformer LID head")
    build_lid_head()
    print("[3/5] Transformer NER head")
    build_ner()
    print(f"[4/5] Classifiers on {default_train_file().name}")
    from src.classify.train_eval import run_train_eval
    run_train_eval(train_file=str(default_train_file()))
    if (DATA_DIR / "real" / "silver_sheet.csv").exists():
        print("[5/5] Discussion filter (private real data found)")
        from src.classify.discussion_filter import main as build_filter
        build_filter()
    else:
        print("[5/5] Discussion filter: using the shipped copy in data/shipped_models/ (training posts are private)")
    print("All models built.")


if __name__ == "__main__":
    main()
