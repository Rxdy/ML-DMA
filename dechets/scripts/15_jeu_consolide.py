"""
Jeu de données consolidé : une ligne par département et par enquête (2009 à 2023,
années impaires), construit à partir de data/raw/.

Sources assemblées :
  - sinoe_chiffres_cles_hors_gravats.csv : tonnage, population, ratio kg/hab (2009-2023) = base
  - sinoe_dma.csv                        : kg/hab par type de déchet, parts par mode de
                                           traitement (2009-2021 seulement)
  - insee_revenu_median_dep_2013_2021.csv: revenu médian (2013-2021 seulement)
  - insee_population_dep_sexe_gca.xls    : structure par âge de la population (2009-2023)
  - processed_clusters_traitement.csv    : cluster de profil de traitement (script 02)

Sorties :
  - data/processed/jeu_consolide.csv : toutes les colonnes, UTF-8, séparateur « , »
  - data/processed/jeu_consolide.tab : même contenu au format natif d'Orange, avec la cible
    (RATIO_DMA) et le rôle de chaque colonne déjà indiqués (voir ROLES plus bas)

Les cases vides sont des données absentes à la source, pas des erreurs : le détail par
type de déchet et par traitement s'arrête en 2021, le revenu va de 2013 à 2021, et
l'enquête précédente n'existe pas en 2009.
"""
import pandas as pd

RAW = "data/raw"
OUT = "data/processed"
ANNEES = [2009, 2011, 2013, 2015, 2017, 2019, 2021, 2023]


def code_dept(serie):
    """Code département sur 2 caractères minimum ('1' -> '01'), comme dans les autres scripts."""
    return serie.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(2)


# --- 1. Base : tonnage, population et ratio par département et par enquête ---
base = pd.read_csv(f"{RAW}/sinoe_chiffres_cles_hors_gravats.csv",
                   encoding="utf-8-sig", sep=";", decimal=",", dtype={"C_DEPT": str})
base = base.rename(columns={"Annee": "ANNEE", "TONNAGE_ DMA": "TONNAGE_DMA"})
base["C_DEPT"] = code_dept(base["C_DEPT"])
assert not base.duplicated(subset=["C_DEPT", "ANNEE"]).any(), "doublon département × année"
n_base = len(base)
print(f"Base : {n_base} lignes, {base['C_DEPT'].nunique()} départements, années {sorted(base['ANNEE'].unique())}")

# Enquête précédente du même département (même logique que le script 03)
base = base.sort_values(["C_DEPT", "ANNEE"]).reset_index(drop=True)
base["RATIO_DMA_lag1"] = base.groupby("C_DEPT")["RATIO_DMA"].shift(1)
base["TONNAGE_DMA_lag1"] = base.groupby("C_DEPT")["TONNAGE_DMA"].shift(1)
df = base

# --- 2. Détail par type de déchet et par traitement (sinoe_dma.csv, 2009-2021) ---
dma = pd.read_csv(f"{RAW}/sinoe_dma.csv", decimal=",", dtype={"C_DEPT": str})
dma["C_DEPT"] = code_dept(dma["C_DEPT"])
cle = ["ANNEE", "C_DEPT", "C_TYP_REG_DECHET", "C_TYP_REG_SERVICE"]
assert not dma.duplicated(subset=cle).any(), "clé répétée dans sinoe_dma.csv"
# Les gravats (07B) viennent des chantiers : exclus, comme dans la cible
dma = dma[dma["C_TYP_REG_DECHET"] != "07B"]

TYPES = {"07A": "KG_HAB_OMR", "07C": "KG_HAB_ENCOMBRANTS", "07D": "KG_HAB_DANGEREUX",
         "07E": "KG_HAB_RECYCLABLES", "07F": "KG_HAB_VERTS", "07Z": "KG_HAB_AUTRES"}
par_type = (dma.pivot_table(index=["C_DEPT", "ANNEE"], columns="C_TYP_REG_DECHET",
                            values="TONNAGE_DMA", aggfunc="sum", fill_value=0)
            .rename(columns=TYPES).reset_index())

TRAITEMENTS = {"02A": "PART_VALO_MATIERE", "02B": "PART_INCINERATION", "02C": "PART_INCINERATION",
               "02D": "PART_STOCKAGE", "02F": "PART_STOCKAGE",
               "02E": "PART_VALO_ORGANIQUE", "02Z": "PART_NON_PRECISE"}
dma["MODE"] = dma["C_TYP_REG_SERVICE"].map(TRAITEMENTS)
par_mode = (dma.pivot_table(index=["C_DEPT", "ANNEE"], columns="MODE",
                            values="TONNAGE_DMA", aggfunc="sum", fill_value=0))
par_mode = (par_mode.div(par_mode.sum(axis=1), axis=0) * 100).reset_index()

# Contrôle croisé : le total par type doit retrouver le tonnage du fichier « chiffres clés »
detail = par_type.merge(par_mode, on=["C_DEPT", "ANNEE"], validate="one_to_one")
detail = detail.merge(base[["C_DEPT", "ANNEE", "TONNAGE_DMA", "VA_POPANNEE"]],
                      on=["C_DEPT", "ANNEE"], how="left", validate="one_to_one")
manquants = detail["VA_POPANNEE"].isna().sum()
print(f"\nDétail sinoe_dma : {len(detail)} départements × années, dont {manquants} absents de la base")
detail = detail.dropna(subset=["VA_POPANNEE"])
total_detail = detail[list(TYPES.values())].sum(axis=1)  # tonnes
ecart = (total_detail / detail["TONNAGE_DMA"] - 1).abs() * 100
print("Écart entre le total par type (sinoe_dma) et TONNAGE_DMA (chiffres clés), en % :")
print(ecart.describe().round(2).to_string())

# Conversion tonnes -> kg par habitant (population du fichier « chiffres clés »)
for col in TYPES.values():
    detail[col] = detail[col] * 1000 / detail["VA_POPANNEE"]
detail = detail.drop(columns=["TONNAGE_DMA", "VA_POPANNEE"])
df = df.merge(detail, on=["C_DEPT", "ANNEE"], how="left", validate="one_to_one")

# --- 3. Revenu médian (INSEE, 2013-2021) ---
rev = pd.read_csv(f"{RAW}/insee_revenu_median_dep_2013_2021.csv", dtype={"C_DEPT": str})
rev["C_DEPT"] = code_dept(rev["C_DEPT"])
assert not rev.duplicated(subset=["C_DEPT", "ANNEE"]).any()
df = df.merge(rev, on=["C_DEPT", "ANNEE"], how="left", validate="one_to_one")

# --- 4. Structure par âge (INSEE, estimation au 1er janvier) ---
CLASSES = {2: "PART_0_19", 3: "PART_20_39", 5: "PART_60_74", 6: "PART_75_PLUS"}
# La classe 40-59 ans (colonne 4) est omise : elle complète les autres à 100 %, la garder
# créerait une colinéarité parfaite pour les régressions.
feuilles = []
classeur = pd.ExcelFile(f"{RAW}/insee_population_dep_sexe_gca.xls")
for annee in ANNEES:
    f = classeur.parse(str(annee), header=None, skiprows=5)
    f = f[f[0].notna() & f[1].notna() & f[7].notna()]
    part = pd.DataFrame({"C_DEPT": code_dept(f[0]), "ANNEE": annee})
    for i, nom in CLASSES.items():
        part[nom] = f[i].astype(float).values / f[7].astype(float).values * 100
    feuilles.append(part)
age = pd.concat(feuilles, ignore_index=True)
age = age.drop_duplicates(subset=["C_DEPT", "ANNEE"])
df = df.merge(age, on=["C_DEPT", "ANNEE"], how="left", validate="one_to_one")

# --- 5. Cluster de profil de traitement (script 02) ---
clusters = pd.read_csv(f"{OUT}/processed_clusters_traitement.csv")[["C_DEPT", "cluster"]]
clusters["C_DEPT"] = code_dept(clusters["C_DEPT"])
df = df.merge(clusters, on="C_DEPT", how="left", validate="many_to_one")
df = df.rename(columns={"cluster": "CLUSTER_TRAITEMENT"})
df["CLUSTER_TRAITEMENT"] = df["CLUSTER_TRAITEMENT"].astype("Int64")

assert len(df) == n_base, "une jointure a changé le nombre de lignes"
assert not df.duplicated(subset=["C_DEPT", "ANNEE"]).any()

# --- Ordre des colonnes et arrondis ---
ordre = ["C_DEPT", "N_DEPT", "C_REGION", "L_REGION", "ANNEE",
         "RATIO_DMA", "TONNAGE_DMA", "VA_POPANNEE", "RATIO_DMA_lag1", "TONNAGE_DMA_lag1",
         "MEDIANE_REVENU", "PART_0_19", "PART_20_39", "PART_60_74", "PART_75_PLUS",
         "CLUSTER_TRAITEMENT",
         "KG_HAB_OMR", "KG_HAB_RECYCLABLES", "KG_HAB_VERTS", "KG_HAB_ENCOMBRANTS",
         "KG_HAB_DANGEREUX", "KG_HAB_AUTRES",
         "PART_VALO_MATIERE", "PART_INCINERATION", "PART_STOCKAGE",
         "PART_VALO_ORGANIQUE", "PART_NON_PRECISE"]
df = df[ordre].sort_values(["C_DEPT", "ANNEE"]).reset_index(drop=True)
df["C_REGION"] = df["C_REGION"].astype(str)
for col in df.columns:
    if col.startswith(("KG_HAB", "PART_")):
        df[col] = df[col].round(2)
df["MEDIANE_REVENU"] = df["MEDIANE_REVENU"].round(0)

df.to_csv(f"{OUT}/jeu_consolide.csv", index=False)

# --- Export au format natif d'Orange (.tab : 3 lignes d'en-tête) ---
# Ligne 1 : noms. Ligne 2 : types (c = numérique, d = catégorie, s = texte).
# Ligne 3 : rôle (class = cible, meta = affichée mais non utilisée par les modèles).
#
# Rôles par défaut, pensés pour la prédiction de RATIO_DMA à l'enquête suivante :
#  - meta : identifiants, et TONNAGE_DMA (= ratio × population, fuite de la cible)
#  - meta : détail par type et par traitement, mesuré dans la MÊME enquête que la cible
#           (les kg/hab par type s'additionnent au ratio). Pour le clustering, les
#           remettre en variables avec le widget Select Columns.
TYPE = {"C_DEPT": "s", "N_DEPT": "s", "C_REGION": "d", "L_REGION": "d", "CLUSTER_TRAITEMENT": "d"}
ROLE = {"RATIO_DMA": "class", "C_DEPT": "meta", "N_DEPT": "meta", "C_REGION": "meta",
        "TONNAGE_DMA": "meta"}
for col in ordre:
    if col.startswith(("KG_HAB", "PART_VALO", "PART_INCINERATION", "PART_STOCKAGE", "PART_NON_PRECISE")):
        ROLE[col] = "meta"

types = [TYPE.get(c, "c") for c in ordre]
roles = [ROLE.get(c, "") for c in ordre]
with open(f"{OUT}/jeu_consolide.tab", "w", encoding="utf-8") as f:
    f.write("\t".join(ordre) + "\n")
    f.write("\t".join(types) + "\n")
    f.write("\t".join(roles) + "\n")
    for _, ligne in df.iterrows():
        f.write("\t".join("" if pd.isna(v) else str(v) for v in ligne) + "\n")

# --- Bilan ---
print(f"\n=== Jeu consolidé : {df.shape[0]} lignes × {df.shape[1]} colonnes ===")
print("Cases vides par colonne :")
print(df.isna().sum()[df.isna().sum() > 0].to_string())
print("\nCases vides par année (détail 2023 absent, revenu 2013-2021, lag absent en 2009) :")
print(df.groupby("ANNEE")[["RATIO_DMA_lag1", "MEDIANE_REVENU", "KG_HAB_OMR", "PART_0_19"]]
      .apply(lambda g: g.isna().sum()).to_string())
print(f"\nÉcrit : {OUT}/jeu_consolide.csv et {OUT}/jeu_consolide.tab")
