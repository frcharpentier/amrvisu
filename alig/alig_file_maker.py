import os
import sys
import json
from tqdm import tqdm
import re
import fire

from amr_utils.amr_readers import AMR_Reader
from alig.framefile_inspect import EXPLICITATION_AMR #expliciter_AMR
from alig.relational_algebra import RELATION
from tools.chainables import CHAINLINK
from alig.alig_tools import (AMR_modif,
    SENTENCE_GRAPH,
    ALIGNEUR,
    prepare_alignments,
    compter_compos_connexes,
    transfo_aligs)

from alig.strategies_syntaxe import definir_strategie

from dependencies import (
        PREFIXE_ALIGNEMENTS,
        AMR_REP_TRAINING,
        AMR_REP_DEV,
        AMR_REP_TEST,
        SNT_REP_TRAINING,
        SNT_REP_DEV,
        SNT_REP_TEST,
        AMR_REP,
        SNT_REP,
    )


@CHAINLINK
def iterate_through_alignments(SOURCE, alignements):
    """Iterating through list, and yielding (idSNT, AlignmentList).
    The AMR object is a member of each alignment object in AlignmentList
    """
    #print(" *** DÉBUT ***")
    for idSNT, listAlig in tqdm(alignements.items()):
        yield idSNT, listAlig

@CHAINLINK
def eliminate_empty(SOURCE):
    """Eliminate AMRs containing only one vertex and no edge.
    """
    for idSNT, listAlig in SOURCE:
        amr = listAlig[0].amr
        if len(amr.edges) == 0:
            continue
        yield idSNT, listAlig

@CHAINLINK
def filter_subgraphs(SOURCE):
    """Eliminate alignments to non connected sub-graphs.
    """
    for idSNT, listAlig in SOURCE:
        eliminer = []
        for i, a in enumerate(listAlig):
            if a.type in ("subgraph", "dupl-subgraph"):
                N = compter_compos_connexes(a.edges)
                if N > 1:
                    #print("AMR %s, tokens %s, %d composantes"%(idSNT, str([a.amr.words[tt] for tt in a.word_ids]), N))
                    eliminer.append(i)
        if len(eliminer) > 0:
            listAlig = [ a for i, a in enumerate(listAlig) if not i in eliminer]
        yield idSNT, listAlig



@CHAINLINK
def filter_subgraph_2(SOURCE):
    """Eliminate alignments to subgraphs linked to rest of the graph through edges
    that are incidents to several vertices of the subgraph.
    """
    for idSNT, listAlig in SOURCE:
        amr = listAlig[0].amr
        eliminer = []
        for i, a in enumerate(listAlig):
            if (a.type in ("subgraph", "dupl-subgraph")) and (len(a.nodes) > 1):
                sommets = [amr.isi_node_mapping[som] for som in a.nodes]
                aretes = [(amr.isi_node_mapping[s], amr.isi_node_mapping[c]) for s, _, c in amr.edges]
                aretes = [(s,c) for s,c in aretes if (s in sommets) != (c in sommets)] # l’opérateur != fait exactement office de ou exclusif.
                aretes = set((s if s in sommets else c) for s, c in aretes)
                if len(aretes) > 1:
                    eliminer.append(i)
        if len(eliminer) > 0:
            listAlig = [ a for i, a in enumerate(listAlig) if not i in eliminer]
        yield idSNT, listAlig


    
        

@CHAINLINK
def iterate_graph(SOURCE, nom_modele):
    """Generate tuples idSNT, amr, G, where G is an instance of the SENTENCE_GRAPH class, ie
    an object containing all edges and alignments in the relational format.
    """
    aligneur = ALIGNEUR(nom_modele)
    for idSNT, listAlig in SOURCE:
        amr = listAlig[0].amr
        mots_amr = amr.words
        snt = amr.metadata["snt"]

        graphe = SENTENCE_GRAPH(amr)
        
        if not snt.startswith(" "):
            snt = " " + snt
        # Add a space in the beginning for better tokenisation.

        trf_grp, amr_grp, toks_transfo = aligneur.aligner_seq(mots_amr, snt)
        #trf-grp is the relation token_id-group, amr_grp is the relation word_id--group,
        # et toks_transfo is the list of the transformer tokens.
        graphe.ajouter_aligs(listAlig, toks_transfo, trf_grp, amr_grp)

        yield idSNT, amr, graphe









@CHAINLINK
def filter_reentrancy(SOURCE):
    for idSNT, amr, graphe in SOURCE:
        if not graphe.verifier_reentrance():
            yield idSNT, amr, graphe

        

@CHAINLINK
def filter_anaphoras_0(SOURCE):
    autorises = ["reentrancy:repetition", "reentrancy:coref"] #"reentrancy:primary"]
    for idSNT, amr, graphe in SOURCE:
        try:
            graphe.traiter_reentrances()
        except AssertionError:
            continue

        yield idSNT, amr, graphe


@CHAINLINK
def filter_anaphoras(SOURCE):
    """Eliminating anomalous anaphoras
    """
    autorises = ["reentrancy:repetition", "reentrancy:coref"] #, "reentrancy:primary"]
    for idSNT, amr, graphe in SOURCE:
        graphe.anaphores_mg = RELATION(*(graphe.REN_mg.sort))
        graphe.anaphores_ag = RELATION(*(graphe.REN_ag.sort))
        if len(graphe.REN_ag) == 0:
            yield idSNT, amr, graphe
            continue
        toks = graphe.tokens
        settoks = set(m for (m, _) in graphe.SG_mg)
        toks_libres = [not t in settoks for t in range(graphe.N)]
        
        graphe.anaphores_mg = graphe.REN_mg.select(lambda x: (x.type in autorises))
        graphe.anaphores_ag = graphe.REN_ag.select(lambda x: (x.type in autorises))#.proj("cible", "type", "groupe").rmdup()
        


        anaph = (graphe.anaphores_mg.p("mot", "groupe") * graphe.anaphores_ag.p("cible", "groupe")).p("mot", "cible", "groupe")

        r1 = (anaph.ren("tok", "c1", "g1") * anaph.ren("tok", "c2", "g2")).s(lambda x: x.c1 < x.c2)
        r2 = r1.p("g1").ren("grp") + r1.p("g2").ren("grp")
        r3 = anaph.s(lambda x: not toks_libres[x.mot]).p("groupe").ren("grp")
        if len(r3) > 0:
            print("Certaines anaphores utilisent des mots déjà reliés à des sommets de l’AMR")
            r2 = r2 + r3
        if len(r2) > 0:
            interdits = set(g for (g,) in r2)
            graphe.anaphores_mg = graphe.anaphores_mg.s(lambda x: not(x.groupe in interdits))
            graphe.anaphores_ag = graphe.anaphores_ag.s(lambda x: not(x.groupe in interdits))
            


        yield idSNT, amr, graphe
        

@CHAINLINK
def compute_token_graph(SOURCE):
    """Computing graph between transformer tokens
    """
    for idSNT, amr, graphe in SOURCE:
        ok = graphe.calculer_graphe_toks()
        if not ok:
            continue
        yield idSNT, amr, graphe


@CHAINLINK
def process_opN(SOURCE):
    """Transforming AMR graph in order to redistribute syntactic relations (:op_N)
    """
    def decompose(rel):
        if rel.startswith(":>"):
            return False
        resu = re.search("^:(\D+)(\d+)$", rel)
        if resu is None:
            return False
        else:
            return resu[1]
    for idSNT, listAlig in SOURCE:
        amr = listAlig[0].amr
        gr = amr.rel_arcs
        aelim = RELATION("source", "label_s", "cible", "rel_N", "rel")
        for s,t,r in gr:
            rel = decompose(r)
            if rel and not rel == "ARG":
                #lbl = amr.nodes[amr.isi_node_mapping[s]]
                lbl = amr.nodes[s]
                if lbl == "and":
                    pass
                aelim.add((s, lbl, t, r, rel))
        
        
        if len(aelim) > 0:
            sommets_pivot = aelim.compter("source", "label_s", "rel")
            for src, lbl, rel, cpt in sommets_pivot:
                clef = "%s_%s_%s"%(lbl, rel, ("N" if (cpt > 1) else "1"))
                (elim_ascen, elim_syntax, elim_descen,
                 distr_parents, distr_enfants,
                 modif_syntax, conj) = definir_strategie(clef)
                if (all(b == False for b in (elim_ascen, elim_syntax, elim_descen,
                            distr_parents, distr_enfants,
                            modif_syntax, conj))):
                    continue
                R = gr.s(lambda x: x.source == src)
                syntax = RELATION("pivot", "cible", "rel_N", "rel")
                descendants = RELATION("pivot", "cible", "rel")
                for s,t,r in R:
                    rel = decompose(r)
                    if rel:
                        syntax.add((s,t,r,rel))
                    else:
                        descendants.add((s,t,r))
                parents = gr.s(lambda x: x.cible == src).ren("source", "pivot", "rel")
                trp_a_elim = RELATION("source", "cible", "relation")
                trp_a_ajou = RELATION("source", "cible", "relation")
                if elim_ascen:
                    trp_a_elim.add(*[(s,t,r) for s,t,r in parents])
                if elim_syntax:
                    trp_a_elim.add(*[(s,t,r) for s,t,r,_ in syntax])
                if elim_descen:
                    trp_a_elim.add(*[(s,t,r) for s,t,r in descendants])
                if distr_parents:
                    R = (parents * (syntax.p("pivot", "cible"))).p("source", "cible", "rel")
                    trp_a_ajou.add(*[(s,t,r) for s,t,r in R])
                if distr_enfants:
                    R = syntax.p("pivot", "cible").ren("pivot", "source")
                    R = (R * descendants).p("source", "cible", "rel")
                    trp_a_ajou.add(*[(s,t,r) for s,t,r in R])
                if modif_syntax:
                    if type(modif_syntax) is dict:
                        syn = modif_syntax["syn"]
                        reverse = modif_syntax["reverse"]
                    else:
                        syn = modif_syntax
                        reverse = False
                    if reverse:
                        trp_a_ajou.add(*[(t,s, syn) for s,t,_,_ in syntax])
                    else:
                        trp_a_ajou.add(*[(s,t, syn) for s,t,_,_ in syntax])
                if conj:
                    R = syntax.p("pivot", "cible")
                    R = (R.ren("pivot", "m1")) * (R.ren("pivot", "m2"))
                    R = (R.p("m1","m2")).s(lambda x: x.m1 != x.m2)
                    trp_a_ajou.add(*[(m1,m2,conj) for m1,m2 in R])

                gr = gr.s(lambda x: not x in trp_a_elim)
                gr = gr.add(*trp_a_ajou)
                amr.rel_arcs = gr

        yield idSNT, listAlig



@CHAINLINK
def write_list(SOURCE, fichier_out = "./AMR_et_graphes_phrases_2.txt", model_name=None): #, explicit_arg=False):
    """Creating final file
    """
    NgraphesEcrits = 0
    limNgraphe = -1
    with open(fichier_out, "w", encoding="UTF-8") as FF:
        if model_name is not None:
            print("# ::model_name %s"%model_name, file=FF)
        for idSNT, amr, graphe in SOURCE:
            #print(idSNT)
            print(amr.amr_to_string(), file=FF)
            jsn = graphe.jsonifier() #explicit_arg)
            print(jsn, file=FF)
            print(file=FF)
            NgraphesEcrits += 1
            if limNgraphe > 0 and NgraphesEcrits > limNgraphe:
                break

@CHAINLINK
def write_lists_split(SOURCE, fichier_out, model_name):
    """Creating three final files for train dev and test.
    """
    if fichier_out.endswith(".txt"):
        fichier_out = fichier_out[:-4]
    fichiers = {
            "train": fichier_out + "_train.txt",
            "dev":   fichier_out + "_dev.txt",
            "test":  fichier_out + "_test.txt",
    }
    FFs = dict()
    with open(fichiers["train"], "w", encoding="UTF-8") as FFtrain:
        if model_name is not None:
            print("# ::model_name %s"%model_name, file=FFtrain)
        FFs["train"] = FFtrain
        with open(fichiers["dev"], "w", encoding="UTF-8") as FFdev:
            if model_name is not None:
                print("# ::model_name %s"%model_name, file=FFdev)
            FFs["dev"] = FFdev
            with open(fichiers["test"], "w", encoding="UTF-8") as FFtest:
                if model_name is not None:
                    print("# ::model_name %s"%model_name, file=FFtest)
                FFs["test"] = FFtest
                for idSNT, amr, graphe in SOURCE:
                    FF = FFs[amr.partition]
                    print(amr.amr_to_string(), file=FF)
                    jsn = graphe.jsonifier() #explicit_arg)
                    print(jsn, file=FF)
                    print(file=FF)
                


def make_aligs(fichier_out="a_tej.txt", split=False, court=False, nom_modele="roberta-base"):
    explicit_arg = True
    kwargs = dict()
    #prefixe_alignements = "../alignement_AMR/leamr/data-release/alignments/ldc+little_prince."
    prefixe_alignements = PREFIXE_ALIGNEMENTS
    kwargs["fichier_sous_graphes"] = prefixe_alignements + "subgraph_alignments.json"
    kwargs["fichier_reentrances"] = prefixe_alignements + "reentrancy_alignments.json"
    kwargs["fichier_relations"] = prefixe_alignements + "relation_alignments.json"
    if split:
        amr_rep_training = AMR_REP_TRAINING
        amr_rep_dev      = AMR_REP_DEV
        amr_rep_test     = AMR_REP_TEST
        snt_rep_training = SNT_REP_TRAINING
        snt_rep_dev      = SNT_REP_DEV
        snt_rep_test     = SNT_REP_TEST
        
    else:
        amr_rep  = AMR_REP
        snt_rep  = SNT_REP
    kwargs["doublons"] = ['DF-201-185522-35_2114.33', 'bc.cctv_0000.167', 'bc.cctv_0000.191', 'bolt12_6453_3271.7']
    # This list is a list of AMR ids that have duplicates. There are four of them.
    # We will discard them, which is easier, and involves only 8 AMR graphs.
    
    if split:
        kwargs["fichiers_amr"] = {
            "train" : [os.path.abspath(os.path.join(amr_rep_training, f)) for f in os.listdir(amr_rep_training)], #[:1]
            "dev" :   [os.path.abspath(os.path.join(amr_rep_dev, f)) for f in os.listdir(amr_rep_dev)], #[:1]
            "test" :  [os.path.abspath(os.path.join(amr_rep_test, f)) for f in os.listdir(amr_rep_test)], #[:1]
        }

        kwargs["fichiers_snt"] = {
            "train": [os.path.abspath(os.path.join(snt_rep_training, f)) for f in os.listdir(snt_rep_training)], #[:1]
            "dev" :  [os.path.abspath(os.path.join(snt_rep_dev, f)) for f in os.listdir(snt_rep_dev)], #[:1]
            "test" : [os.path.abspath(os.path.join(snt_rep_test, f)) for f in os.listdir(snt_rep_test)], #[:1]
        }
        if court:
            kwargs["fichiers_amr"]["train"] = kwargs["fichiers_amr"]["train"][:1]
            kwargs["fichiers_amr"]["dev"] = kwargs["fichiers_amr"]["dev"][:1]
            kwargs["fichiers_amr"]["test"] = kwargs["fichiers_amr"]["test"][:1]
            kwargs["fichiers_snt"]["train"] = kwargs["fichiers_snt"]["train"][:1]
            kwargs["fichiers_snt"]["dev"] = kwargs["fichiers_snt"]["dev"][:1]
            kwargs["fichiers_snt"]["test"] = kwargs["fichiers_snt"]["test"][:1]
    else:
        kwargs["fichiers_amr"] = [os.path.abspath(os.path.join(amr_rep, f)) for f in os.listdir(amr_rep)]
        kwargs["fichiers_snt"] = [os.path.abspath(os.path.join(snt_rep, f)) for f in os.listdir(snt_rep)]
        if court:
            kwargs["fichiers_amr"] = kwargs["fichiers_amr"][:1]
            kwargs["fichiers_snt"] = kwargs["fichiers_snt"][:1]
    

    alignements = prepare_alignments(explicit_arg=explicit_arg, **kwargs)
    chaine = iterate_through_alignments(alignements) >> eliminate_empty()
    chaine = chaine >> filter_subgraphs() >> filter_subgraph_2()
    chaine = chaine >> process_opN()
    chaine = chaine >> iterate_graph(nom_modele) >> filter_anaphoras()
    chaine = chaine >> compute_token_graph()
    if split:
        chaine = chaine >> write_lists_split(fichier_out = fichier_out, model_name=nom_modele)
    else:
        chaine = chaine >> write_list(fichier_out = fichier_out, model_name=nom_modele) #, explicit_arg=explicit_arg)
    print("\n%s\n"%chaine.docu)
    chaine.enchainer()