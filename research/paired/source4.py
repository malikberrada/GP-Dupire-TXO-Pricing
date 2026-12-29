"""Read one locked JCF 3 run, either in place or from a ZIP, without extraction."""

from base4 import Path, require, IX, np, pd, hashlib
import zipfile
import json
import io


class Bundle:
    def __init__(self, source, run="auto"):
        self.src = Path(source)
        require(self.src.exists(), "Source absente " + str(source))
        self.z = None
        if self.src.is_file():
            self.z = zipfile.ZipFile(self.src)
            names = self.z.namelist()
            require(len(set(names)) == len(names), "Noms en double dans le ZIP")
            self.root = {
                s[: -len("validated.json")]
                for s in names
                if s.endswith("/validated.json") or s == "validated.json"
            }
        else:
            self.root = [
                str(x.parent)
                for x in (
                    [self.src / "validated.json"]
                    if (self.src / "validated.json").is_file()
                    else self.src.glob("*/validated.json")
                )
            ]
        require(
            bool(self.root), "Indiquer le dossier b3, un passage complet ou son ZIP"
        )

        def rank(q):
            s = Path(q).name
            return ("cu-" not in s, s)

        if run != "auto":
            self.root = [x for x in self.root if Path(x).name == run]
            require(len(self.root) == 1, "Passage absent ou ambigu")
        self.root = sorted(self.root, key=rank)[0]
        self.name = Path(self.root).name
        self.hashes = json.loads(self.raw("validated.json"))
        self.digest = hashlib.sha256(self.raw("validated.json")).hexdigest()

    def raw(self, f):
        if self.z:
            return self.z.read(self.root + f)
        return (Path(self.root) / f).read_bytes()

    def bytes(self, f):
        data = self.raw(f)
        require(
            hashlib.sha256(data).hexdigest() == self.hashes[f],
            "Signature JCF 3 non reconnue " + f,
        )
        return data

    def config(self):
        cfg = json.loads(self.bytes("v2/selection.json"))
        require(
            cfg["prior"]["last"] < 20230101 and cfg["calibration_end"] == 20241231,
            "Date d’apprentissage inattendue",
        )
        require(
            json.loads(self.bytes("comparaison/bilan.json"))["supplemental_quotes"]
            is None,
            "Cette version attend le benchmark 1.0.0 sans ajout",
        )
        return cfg

    def reference(self, truth):
        # Called only once the original model and all matched predictions have been generated.
        frame = pd.read_csv(
            io.BytesIO(self.bytes("comparaison/mensuel.csv.gz")),
            usecols=IX
            + [
                "f",
                "d",
                "bid",
                "ask",
                "Dupire_v2",
                "Regime_original",
                "Regime_disponible",
            ],
            compression="gzip",
            float_precision="round_trip",
        )
        x = frame.set_index(IX, verify_integrity=True)
        truth = truth.set_index(IX, verify_integrity=True)
        require(
            len(truth) == len(x) and truth.index.isin(x.index).all(),
            "Clés JCF 3 incompatibles",
        )
        x = x.loc[truth.index]
        require(
            np.array_equal(
                x[["bid", "ask", "f"]].values, truth[["bid", "ask", "f"]].values
            )
            and np.max(abs(x.d - truth.d)) < 1e-12,
            "Cotations de test incompatibles",
        )
        return x.reset_index()

    def episode(self, name):
        require(name in ["papier", "temporel"], "Épisode inconnu")
        return pd.read_csv(
            io.BytesIO(self.bytes("comparaison/" + name + ".csv")),
            float_precision="round_trip",
        )
