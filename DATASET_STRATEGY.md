# Dataset Strategy

## Sources

Support:
- Hugging Face Hub datasets by repository ID, configuration and split;
- local JSONL and JSON;
- CSV and TXT;
- Parquet where the relevant optional dependency is installed;
- user-created conversational and tool-use examples.

The app must display dataset license and provenance information when available. It must not imply that a dataset is legally or ethically safe merely because it is hosted on Hugging Face.

## Canonical internal formats

### Pretraining
A sequence of text documents with source metadata and stable document identifiers.

### Instruction tuning
A conversation represented as ordered messages with role, content and optional structured metadata. Preserve system, user, assistant and tool roles rather than flattening everything into plain text.

### Tool use
Conversation messages plus explicit tool definitions and structured assistant tool-call records, followed by tool-result messages. Preserve call IDs and ordering when present.

Backend-specific serializers convert canonical records to the format expected by the selected trainer.

## Dataset Studio workflow

1. Import source and record immutable origin.
2. Inspect columns, examples, types and splits.
3. Select or map fields.
4. Normalise records into canonical format.
5. Validate required roles, message order and content.
6. Detect empty, malformed and duplicate records.
7. Apply explicit quality and safety filters.
8. Split into train, validation and test sets with reproducible seed.
9. Inspect representative samples from every split.
10. Save a versioned manifest and content hashes.

## Data quality

Checks should include:
- malformed encoding and invalid records;
- empty or near-empty samples;
- duplicate and near-duplicate content;
- abnormal length distribution;
- role/order errors in conversations;
- missing or malformed tool schemas;
- leakage between train and evaluation splits;
- unsafe or irrelevant examples based on project policy;
- source/license metadata gaps.

Filtering is visible and reversible. Never silently discard data. Show counts and reasons for every transformation.

## Hugging Face Hub handling

- Support repository ID, optional configuration and split selection.
- Support streaming as an explicit mode.
- Cache downloads outside the Git repository.
- Record dataset revision when available.
- Allow offline use of previously downloaded data.
- Handle authentication through secure credential storage or environment configuration; never log tokens.

## Dataset manifests

Each dataset version records:
- dataset ID and version;
- original source and revision;
- license metadata as reported by source;
- selected configuration and split;
- schema mapping;
- transformation sequence and parameters;
- train/validation/test seed and proportions;
- record counts and content hashes;
- creation timestamp and application version.

## Licensing and responsible use

Model Forge should surface dataset and source licenses, terms and provenance. It cannot determine legal permission from a missing or ambiguous license field. Users must review terms for their intended use. The project should provide warnings, not legal guarantees.
