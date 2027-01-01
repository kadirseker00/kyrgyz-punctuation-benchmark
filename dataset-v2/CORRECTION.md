# Correction to the Kyrgyz news benchmark

The news data in the original benchmark release (Zenodo DOI 10.5281/zenodo.23959428) were affected by an import error. The input file was unchanged. Our reader inferred a space as the field separator in a comma-delimited file. Of 1,250 original news test records, 986 included the publisher name, 259 contained only part of an article and five crossed source-record boundaries. The same issue affected 3,198 of the 3,200 news articles in the main training subset.

The corrected reader checks the `text,source` header and uses only the text field. We rebuilt the news pool, duplicate groups and partitions. The corrected test still has 1,250 articles, but its membership changed and its word count rose from 220,839 to 303,944. Document IDs alone cannot be used to match records between versions. The Wikipedia pool and partitions are unchanged.

Results on the original news split and models trained with the original news pool, including mixed models, belong to the earlier version. Do not combine old news predictions with the corrected references or treat a score difference across versions as an estimate of the effect of the import error. For the revised evaluation we retrained the systems that used our news data and recomputed transfer to the corrected test where model weights were available.

The corrected split is identified as `r6-csv-corrected`. The SHA-256 digest of the corrected news JSONL is `a4d56330f23a4b9a2cecc7c2741714ec2cf34cb429f3d8d8fa1b0dee920ac322`. This correction concerns record parsing. The written labels still reflect the source punctuation and have not undergone independent linguistic annotation.
