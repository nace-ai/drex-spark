# Changelog

## 0.1.4

No change to the package's code; the version moves so PyPI shows the new description and keywords.

- The PyPI description leads with the task: classify text rows in PySpark and Databricks SQL, with calibrated
  probabilities as Spark columns.
- PyPI keywords add `databricks-sql`, `content-moderation`, `batch-inference`, `pandas-udf` and
  `calibrated-probabilities`.

## 0.1.3

No change to the package's code; the version moves so PyPI shows the current README.

- The README has a "Use it for" section that links the task guides: classifying text with probabilities (support
  tickets, moderation) and LLM-as-a-judge.
- PyPI keywords add `text-classification` and `llm-as-a-judge`.

## 0.1.2

- Images work with the models Drex serves today. `drex-max-v1.2` and `drex-max-v2` read images, so an image call with
  `drex-latest` (today `drex-max-v2`), `drex-max-v2`, or the default `drex-max` (a retired id Drex answers with
  `drex-max-v1.2`) is no longer refused with "does not read images". `drex-max` and `drex-max-v1.1` still read images
  on a base URL that serves them as versions.
- The "does not read images" error suggests `drex-latest` or `drex-max-v2`.
- The README and API reference name `drex-latest` or `drex-max-v2` for images.
- Default models are unchanged.

## 0.1.1

- First release on PyPI.
