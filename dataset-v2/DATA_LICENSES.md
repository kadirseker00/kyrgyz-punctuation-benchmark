# Component licenses and credits

The MIT license in `LICENSE` covers the source code, tests and verification programs. Each source retains its own terms. A catalog label for the overall record does not replace these terms.

## News

The Cramer Project and AkylAI contributors, [Kyrgyz News Corpus](https://huggingface.co/datasets/the-cramer-project/Kyrgyz_News_Corpus/tree/a7e5ac9c28b86f07c1ad4db1d9c095deb03e46c9), revision `a7e5ac9c28b86f07c1ad4db1d9c095deb03e46c9`. The retained sources are Sputnik, Kloop and 24.kg. Outlet attribution appears in the `source` field. News text and its derivatives retain [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The upstream dataset description specifies research use. We parsed the original CSV as text and outlet fields, cleaned the articles, normalized and tokenized the text, extracted punctuation labels and assigned split groups. Version 2.0 corrects the CSV import and rebuilds the news partition.

## Wikipedia

[Kyrgyz Wikipedia](https://ky.wikipedia.org/) contributors. Page titles, revision links and author histories appear in `wikipedia_attribution.csv`. Wikipedia text and its derivatives retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and page-specific notices. See the [Wikimedia Terms of Use](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use). We selected non-redirect main-namespace pages, removed markup, normalized and tokenized text, extracted punctuation labels and assigned split groups. Version 2.0 preserves the original frozen Wikipedia pool and split.

The two source pools and their prediction streams remain separate. Keep these credits and the applicable source terms when reusing or redistributing material. No model weights or speech material are supplied.
