"""Populate species-details.json and models/class_details.*.json from iNaturalist taxonomy."""

import csv
import glob
import io
import json
import os
import re
import tempfile
import urllib.request
import zipfile

INAT_DWCA_URL = "https://www.inaturalist.org/taxa/inaturalist-taxonomy.dwca.zip"
USER_AGENT = "insect-id-species-mapper/1.0"

# Curated mappings for synonyms/taxa absent from the iNaturalist DwC-A snapshot
MANUAL_OVERRIDES = {
    "aemene-maculifascia": "Footman Moth",
    "aemene-taprobanis": "Footman Moth",
    "aglaopus-decussata": "Picture-winged Leaf Moth",
    "aglaopus-industa": "Picture-winged Leaf Moth",
    "antitrygodes-cuneilinea": "Geometer Moth",
    "autoba-silicula": "Owlet Moth",
    "bepea-tranquillalis": "Snout Moth",
    "cacyparia-insolitata": "Tuft Moth",
    "caligula-simla": "Silkmoth",
    "childrena-childreni": "Large Silverstripe Butterfly",
    "chloropetalia-olympicus": "Skydragon",
    "chloropetalia-selysi": "Skydragon",
    "cosmophila-flava": "Cotton Looper Moth",
    "digama-hearseyana": "Erebid Moth",
    "digama-insulana": "Erebid Moth",
    "digama-marchalii": "Erebid Moth",
    "gonerda-perornata": "Tiger Moth",
    "heterorrhina-elegans": "Green Flower Chafer",
    "himalagrion-exclamatione": "Pond Damselfly",
    "leucostola-argyrosticta": "Magpie Moth",
    "lyclene-undulosa": "Footman Moth",
    "neotanna-thalia": "Cicada",
    "ochus-subvittatus": "Tiger Hopper Butterfly",
    "ophthalmitis-herbidaria": "Geometer Moth",
    "ophthalmitis-kalakadaria": "Geometer Moth",
    "ophthalmitis-spp": "Geometer Moth spp.",
    "ophthalmitis-xanthypochlora": "Geometer Moth",
    "paliga-damastesalis": "Teak Skeletonizer Moth",
    "paraplastis-hampsoni": "Erebid Moth",
    "pericallia-matherana": "Tiger Moth",
    "planaeschna-intersedens": "Hawker Dragonfly",
    "planaeschna-poumai": "Hawker Dragonfly",
    "planaeschna-spp": "Hawker Dragonfly spp.",
    "pleuroptya-balteata": "Pearl Moth",
    "pleuroptya-iopasalis": "Pearl Moth",
    "polycanthagyna-erythromelas": "Hawker Dragonfly",
    "polycanthagyna-ornithocephala": "Hawker Dragonfly",
    "shafferiella-hamifera": "Picture-winged Leaf Moth",
    "striatella-multistriata": "Footman Moth",
    "striatella-nigralba": "Footman Moth",
    "striatella-pluma": "Footman Moth",
    "teinoptila-spp": "Ermine Moth spp.",
    "thymistida-spp": "Hooktip Moth spp.",
    "watanabeopetalia-atkinsoni": "Skydragon",
}

# Plural-to-singular rules for converting higher-taxon common names (e.g., "Monkey Moths")
# into species-level common names (e.g., "Monkey Moth").
PLURAL_SUFFIXES = [
    ("Butterflies", "Butterfly"),
    ("butterflies", "butterfly"),
    ("Dragonflies", "Dragonfly"),
    ("dragonflies", "dragonfly"),
    ("Damselflies", "Damselfly"),
    ("damselflies", "damselfly"),
    ("Fireflies", "Firefly"),
    ("fireflies", "firefly"),
    ("Mayflies", "Mayfly"),
    ("mayflies", "mayfly"),
    ("Sawflies", "Sawfly"),
    ("sawflies", "sawfly"),
    ("Caddisflies", "Caddisfly"),
    ("caddisflies", "caddisfly"),
    ("Hoverflies", "Hoverfly"),
    ("hoverflies", "hoverfly"),
    ("Flies", "Fly"),
    ("flies", "fly"),
    ("Moths", "Moth"),
    ("moths", "moth"),
    ("Hawkmoths", "Hawkmoth"),
    ("hawkmoths", "hawkmoth"),
    ("Skippers", "Skipper"),
    ("skippers", "skipper"),
    ("Cicadas", "Cicada"),
    ("cicadas", "cicada"),
    ("Beetles", "Beetle"),
    ("beetles", "beetle"),
    ("Weevils", "Weevil"),
    ("weevils", "weevil"),
    ("Mantises", "Mantis"),
    ("mantises", "mantis"),
    ("Mantids", "Mantid"),
    ("mantids", "mantid"),
    ("Grasshoppers", "Grasshopper"),
    ("grasshoppers", "grasshopper"),
    ("Crickets", "Cricket"),
    ("crickets", "cricket"),
    ("Katydids", "Katydid"),
    ("katydids", "katydid"),
    ("Cockroaches", "Cockroach"),
    ("cockroaches", "cockroach"),
    ("Wasps", "Wasp"),
    ("wasps", "wasp"),
    ("Bees", "Bee"),
    ("bees", "bee"),
    ("Ants", "Ant"),
    ("ants", "ant"),
    ("Bugs", "Bug"),
    ("bugs", "bug"),
    ("Hoppers", "Hopper"),
    ("hoppers", "hopper"),
    ("Aphids", "Aphid"),
    ("aphids", "aphid"),
    ("Insects", "Insect"),
    ("insects", "insect"),
    ("Spiders", "Spider"),
    ("spiders", "spider"),
    ("Lacewings", "Lacewing"),
    ("lacewings", "lacewing"),
    ("Termites", "Termite"),
    ("termites", "termite"),
    ("Earwigs", "Earwig"),
    ("earwigs", "earwig"),
    ("Stick Insects", "Stick Insect"),
    ("Leafhoppers", "Leafhopper"),
    ("Planthoppers", "Planthopper"),
    ("Treehoppers", "Treehopper"),
    ("Froghoppers", "Froghopper"),
    ("Spittlebugs", "Spittlebug"),
    ("Shield Bugs", "Shield Bug"),
    ("Stink Bugs", "Stink Bug"),
    ("Assassin Bugs", "Assassin Bug"),
    ("Ladybugs", "Ladybug"),
    ("Ladybirds", "Ladybird"),
    ("Longhorns", "Longhorn"),
    ("Blues", "Blue"),
    ("Swallowtails", "Swallowtail"),
    ("Whites", "White"),
    ("Yellows", "Yellow"),
    ("Sulphurs", "Sulphur"),
    ("Nymphs", "Nymph"),
    ("Satyrs", "Satyr"),
    ("Browns", "Brown"),
    ("Fritillaries", "Fritillary"),
    ("fritillaries", "fritillary"),
    ("Metalmarks", "Metalmark"),
    ("Hairstreaks", "Hairstreak"),
    ("Coppers", "Copper"),
    ("Skimmers", "Skimmer"),
    ("Darters", "Darter"),
    ("Clubtails", "Clubtail"),
    ("Hawkers", "Hawker"),
    ("Emeralds", "Emerald"),
    ("Spreadwings", "Spreadwing"),
    ("Bluets", "Bluet"),
    ("Forktails", "Forktail"),
    ("Threadtails", "Threadtail"),
]


def singularize_group_name(name: str) -> str:
    """Convert a plural higher-taxon common name to singular form."""
    # Strip trailing "and allies" before singularizing (e.g. "Emerald Moths and Allies" -> "Emerald Moth")
    name = re.sub(r"\s+and\s+allies$", "", name, flags=re.IGNORECASE).strip()
    for plural, singular in PLURAL_SUFFIXES:
        if name.endswith(plural):
            return name[: -len(plural)] + singular
    # Generic trailing 's' fallback (avoiding words ending in 'ss', 'us', 'is', 'ies')
    if name.endswith("s") and not name.endswith(("ss", "us", "is", "as", "os", "ies")):
        return name[:-1]
    return name


def clean_common_name(name: str) -> str:
    """Normalize capitalization and whitespace of a common name."""
    name = re.sub(r"\s+", " ", name).strip()
    words = name.split()
    return " ".join(
        "spp." if w.lower() in ("spp", "spp.") else (w[0].upper() + w[1:] if w else w)
        for w in words
    )


def key_to_query_name(key: str):
    """Convert a dataset class slug into a scientific query name and spp flag."""
    k = re.sub(r"-early$", "", key)
    m = re.match(r"^([a-z]+)-(?:[a-z]+-)?(?:spp|genera|genera-spp)$", k)
    if m:
        return m.group(1).capitalize(), True
    parts = k.split("-")
    if len(parts) >= 2:
        return parts[0].capitalize() + " " + " ".join(parts[1:]), False
    return k.capitalize(), False


def sanitize_existing_details(details: dict) -> dict:
    """Remove -early keys and fix malformed common names in species-details.json."""
    cleaned = {}
    for k, v in details.items():
        if k.endswith("-early"):
            continue
        if not isinstance(v, dict) or not v.get("name"):
            continue
        name = v["name"].strip()
        # Fix Wikipedia extraction artifacts
        if "called the hairy caterpillar" in name.lower():
            continue
        if name.lower().startswith("commonly called the "):
            name = name[len("commonly called the ") :]
        # Fix "Allie" / "and Allies" artifacts from previous runs
        if name.lower().endswith(" and allie") or name.lower().endswith(" and allies"):
            name = singularize_group_name(re.sub(r"\s+and\s+allies?$", "", name, flags=re.IGNORECASE).strip())
        # Fix "<Plural> spp." like "Old World Goat Moths spp."
        if name.lower().endswith(" spp."):
            base = singularize_group_name(name[:-5].strip())
            name = f"{base} spp."
        cleaned[k] = {"name": clean_common_name(name)}
    return cleaned


def load_all_model_species():
    """Collect all unique species keys across models/class_details.*.json and models/classes.*.json."""
    all_species = set()
    for f in sorted(glob.glob("models/class_details.*.json")):
        with open(f, "r", encoding="utf-8") as fp:
            all_species.update(json.load(fp).keys())
    for f in sorted(glob.glob("models/classes.*.json")):
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
            if isinstance(data, list):
                all_species.update(data)
    return sorted(all_species)


def build_inat_lookup(zip_path: str, target_sci_lower: set):
    """Stream iNaturalist DwC-A to build taxon hierarchy and English vernacular lookup."""
    taxa = {}  # id -> (parent_id, rank, sci_lower)
    sci_to_ids = {}  # sci_lower -> [id, ...]

    with zipfile.ZipFile(zip_path) as z:
        print("Reading taxa.csv from iNaturalist archive...")
        with z.open("taxa.csv") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
            for row in reader:
                if row.get("kingdom") not in ("Animalia", ""):
                    continue
                tid = row["id"]
                # parentNameUsageID may be a full URL like https://www.inaturalist.org/taxa/12345
                raw_parent = row.get("parentNameUsageID", "")
                pid = raw_parent.rsplit("/", 1)[-1] if raw_parent else ""
                rank = row.get("taxonRank", "")
                sci = row.get("scientificName", "").strip().lower()
                taxa[tid] = (pid, rank, sci)
                if sci in target_sci_lower:
                    sci_to_ids.setdefault(sci, []).append(tid)

        print(f"Loaded {len(taxa)} Animalia taxa; matched {len(sci_to_ids)} target names.")

        id_to_english = {}
        print("Reading VernacularNames-english.csv...")
        with z.open("VernacularNames-english.csv") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))
            for row in reader:
                tid = row["id"]
                vname = row["vernacularName"].strip()
                if vname and tid not in id_to_english:
                    id_to_english[tid] = vname

    print(f"Loaded {len(id_to_english)} English vernacular names.")
    return taxa, sci_to_ids, id_to_english


def find_common_name_in_tree(tid: str, taxa: dict, id_to_english: dict, is_spp: bool):
    """Return exact common name or walk up parent taxa until an English common name is found."""
    if tid in id_to_english:
        cname = clean_common_name(id_to_english[tid])
        return f"{singularize_group_name(cname)} spp." if is_spp else cname

    # Walk up parent taxa (limit depth to avoid cycles; stop above class)
    curr = tid
    visited = set()
    for _ in range(12):
        if curr not in taxa or curr in visited:
            break
        visited.add(curr)
        pid, rank, _ = taxa[curr]
        if rank in ("class", "phylum", "kingdom"):
            break
        if pid in id_to_english:
            cname = clean_common_name(id_to_english[pid])
            sing = singularize_group_name(cname)
            return f"{sing} spp." if is_spp else sing
        curr = pid
    return None


def main():
    with open("species-details.json", "r", encoding="utf-8") as fp:
        raw_details = json.load(fp)

    details = sanitize_existing_details(raw_details)
    print(f"Sanitized species-details.json: {len(raw_details)} -> {len(details)} entries (removed -early & bad artifacts)")

    for k, cname in MANUAL_OVERRIDES.items():
        if k not in details:
            details[k] = {"name": cname}

    all_species = load_all_model_species()
    non_early_missing = [k for k in all_species if not k.endswith("-early") and k not in details]
    print(f"Non-early species missing common names: {len(non_early_missing)}")

    if non_early_missing:
        # Map query names (and genus fallbacks for spp/subspecies) to keys
        target_sci_lower = set()
        key_queries = {}
        for k in non_early_missing:
            qn, is_spp = key_to_query_name(k)
            qlow = qn.lower()
            target_sci_lower.add(qlow)
            # Also add genus as fallback in case the species isn't in taxa.csv
            genus_low = qlow.split()[0]
            target_sci_lower.add(genus_low)
            key_queries[k] = (qlow, genus_low, is_spp)

        tmp_fd, tmp_zip = tempfile.mkstemp(suffix=".zip")
        os.close(tmp_fd)
        try:
            print("Downloading iNaturalist taxonomy archive...")
            req = urllib.request.Request(INAT_DWCA_URL, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp_zip, "wb") as f:
                f.write(r.read())

            taxa, sci_to_ids, id_to_english = build_inat_lookup(tmp_zip, target_sci_lower)
        finally:
            if os.path.exists(tmp_zip):
                os.remove(tmp_zip)

        exact_or_ancestor_added = 0
        for k, (qlow, genus_low, is_spp) in key_queries.items():
            cname = None
            for tid in sci_to_ids.get(qlow, []):
                cname = find_common_name_in_tree(tid, taxa, id_to_english, is_spp)
                if cname:
                    break
            if not cname:
                for tid in sci_to_ids.get(genus_low, []):
                    cname = find_common_name_in_tree(tid, taxa, id_to_english, is_spp)
                    if cname:
                        break
            if cname:
                details[k] = {"name": cname}
                exact_or_ancestor_added += 1

        print(f"Added {exact_or_ancestor_added} entries via iNaturalist taxonomy & hierarchy.")

    sorted_details = dict(sorted(details.items()))
    with open("species-details.json", "w", encoding="utf-8") as fp:
        json.dump(sorted_details, fp, indent=4, ensure_ascii=False)
        fp.write("\n")

    print(f"Final species-details.json count (non-early only): {len(sorted_details)}")

    # Now update all models/class_details.*.json (including -early stages!)
    for path in sorted(glob.glob("models/class_details.*.json")):
        with open(path, "r", encoding="utf-8") as fp:
            cdata = json.load(fp)
        filled_before = sum(1 for v in cdata.values() if isinstance(v, dict) and v.get("name"))
        for k, v in cdata.items():
            if not isinstance(v, dict):
                continue
            if k.endswith("-early"):
                base = k[:-6]
                if base in sorted_details:
                    v["name"] = f"{sorted_details[base]['name']} (Early Stage)"
            elif k in sorted_details:
                # Overwrite any bad previous entries as well as empty ones
                if (
                    not v.get("name")
                    or "called the hairy caterpillar" in v["name"].lower()
                    or v["name"].lower().startswith("commonly called the ")
                    or v["name"].lower().endswith((" and allie", " and allies", " spp."))
                ):
                    v["name"] = sorted_details[k]["name"]
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(cdata, fp, indent=4, ensure_ascii=False)
            fp.write("\n")
        filled_after = sum(1 for v in cdata.values() if isinstance(v, dict) and v.get("name"))
        print(f"{path}: {filled_before} -> {filled_after} / {len(cdata)} total")


if __name__ == "__main__":
    main()
