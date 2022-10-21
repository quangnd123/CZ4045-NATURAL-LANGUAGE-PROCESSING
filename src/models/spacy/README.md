## Usefull Commands

```
python -m spacy init fill-config ./src/models/spacy/transformer1/base_config.cfg ./src/models/spacy/transformer1/config.cfg
```

```
python -m spacy train ./src/models/spacy/large1/config.cfg --output ./models/large1/output --paths.train ./data/spacy/train.spacy --paths.dev ./data/spacy/valid.spacy
```
