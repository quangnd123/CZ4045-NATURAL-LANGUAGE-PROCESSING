import spacy

nlp = spacy.load("../../models/fast1/model-best")

doc = nlp("This video sucks.")
print(doc.cats)
