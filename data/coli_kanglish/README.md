# CoLI-Kanglish (ICON 2022) — word-level LID, Roman-script Kannada–English

Human-annotated words with tags `kn`, `en`, `en-kn`, `name`, `location`, `other`
(train 14,847 rows, test 4,585 rows).

- Shared task: *CoLI-Kanglish: Word Level Language Identification in Code-mixed Kannada-English Texts*, ICON 2022
  (overview: https://aclanthology.org/2022.icon-wlli.8).
- Files mirrored from https://github.com/pritamdeka/CoLI-Kanglish (MIT License, © 2022 pritamdeka).

Used by `python -m src.eval_coli data/coli_kanglish` to (1) evaluate our LID on human labels and
(2) train the char n-gram LID model (`models/lid_coli.pkl`) used by the classical normaliser.
