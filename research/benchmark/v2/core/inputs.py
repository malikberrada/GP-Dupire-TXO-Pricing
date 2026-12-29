from common import np, pd, tag, key, sha, read
import hashlib


def book_key(f):
    b = f.train
    source = "monthly" if f.case in ("distributed", "sparse") else "paper"
    arr = np.asarray([b.f, round(b.d, 12), round(365 * b.t)], dtype="<f8")
    sig = hashlib.sha256(
        arr.tobytes() + np.asarray([b.k, b.cp, b.bid, b.ask], dtype="<f8").tobytes()
    ).hexdigest()
    return f"{source}/{f.case}/{int(f.day)}/{round(365 * b.t)}/{sig}"


def anchor(win, test):
    cur = win / "courbes"
    report = read(cur / "bilan.json")
    if (
        sha(cur / "windows.npz") != report["state_sha256"]
        or sha(cur / "dupire.json.gz") != report["dupire_sha256"]
    ):
        raise ValueError("Archive de calibration incoherente")
    with np.load(cur / "windows.npz", allow_pickle=False) as z:
        records = {
            k: (v, w) for k, v, w in zip(z["keys"], z["params"], z["solver_status"])
        }
    if set(records) != {book_key(f) for f in test}:
        raise ValueError("Empreintes des carnets incompatibles")
    s = pd.read_csv(cur / "solveurs.csv").set_index("key")
    if len(s) != len(records) or not s.index.is_unique:
        raise ValueError("Liste des solveurs")
    for k, (_, w) in records.items():
        if not np.array_equal(
            w, s.loc[k, ["SSVI_status", "SVI_status", "SVI_hist_status"]].values
        ):
            raise ValueError("Statuts incoherents")
    return {tag(key(f)): records[book_key(f)] for f in test}


def svi_jobs(test, obs, prior, anchors):
    return {
        tag(key(f)): (
            obs[tag(key(f))],
            f.train.t,
            prior,
            anchors[tag(key(f))][0] if anchors else None,
        )
        for f in test
    }
