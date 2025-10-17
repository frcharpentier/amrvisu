from sentence_transformers import SentenceTransformer

def classer_adjectifs(SOURCE):
    model = SentenceTransformer("all-MiniLM-L6-v2")
    for mot, numero, argus in SOURCE:
        if len(argus) == 1:
            argus = {k+"#": v for k,v in argus.items()}
        else:
            clefs = ["ARG0", "ARG1"] #, "ARG2"]
            clefs = [k for k in clefs if k in argus]
            sentences = ["the subject is %s"%argus[k] for k in clefs]
            clefs = [None] + clefs
            sentences = ["the subject is %s"%mot] + sentences
            #calcul des plongements
            embeddings = model.encode(sentences)
            #calcul des similarités
            similarities = model.similarity(embeddings, embeddings)
            sim = similarities[0,:].numpy().tolist()
            sim[0] = 0. #Éliminer la similarité de la question avec elle-même
            sim = [(i,s) for i, s in enumerate(sim)]
            idx_maxi = max(sim, key=lambda x: x[1])[0]
            clef = clefs[idx_maxi]
            argus[clef+"#"] = argus[clef]
            del argus[clef]
        yield mot, numero, argus


source = [('abominable', 2, {'ARG0': 'entity deeming arg1 abominable', 'ARG1': 'snowman, or other deplorable thing'})]

classer_adjectifs(source)