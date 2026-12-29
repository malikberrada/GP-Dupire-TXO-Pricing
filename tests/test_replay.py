import json
import numpy as np
import pandas as pd
import pytest
from better_dupire import fit, Engine
from better_dupire.market import verify_data, paper, load_quotes, monthly, split
from better_dupire.experiment import wing
from better_dupire.optimize import prepare
from better_dupire.cli import main
from better_dupire.scoring import bootstrap


def test_files():
    assert verify_data() >= 8
    assert len(load_quotes()) == 499017


def test_reference():
    f, ref = next((f, r) for f, r in paper() if f.case == "five_train_only")
    a = f.train
    b = f.test
    assert len(b.mid) == 180
    assert sum(abs(ref.regime - b.mid) <= b.half + 1e-5) == 126
    sl = fit(a)
    assert sum(abs(sl.price(a.k, a.cp) - a.mid) <= a.half) == 10
    pred = sl.price(b.k, b.cp)
    assert np.sqrt(np.mean((pred - b.mid) ** 2)) == pytest.approx(4.78526, abs=0.005)
    b.ask[:] += 1e6
    np.testing.assert_allclose(pred, fit(a).price(b.k, b.cp), atol=1e-9)


def test_bounds():
    x = wing()
    assert x["five"]["upper"] == pytest.approx(220.32786885, abs=1e-6)
    assert x["plus_44200"]["upper"] == pytest.approx(12.8280543, abs=1e-6)
    assert x["all"]["upper"] == pytest.approx(x["plus_44200"]["upper"], abs=1e-6)
    assert x["all"]["lower"] == pytest.approx(0)


def test_cutoff():
    df = load_quotes()
    day, b = next(monthly(df[df.date == 20261222]))
    for name in ["sparse", "distributed"]:
        f = split(day, b, name)
        assert not np.intersect1d(f.train.k, f.test.k).size
        with pytest.raises(ValueError):
            prepare([f], Engine())


def test_blocks_paired():
    z = pd.DataFrame(
        dict(case="X", date=np.repeat(range(32), 2), bid=0.0, ask=2.0, A=2.0, B=3.0)
    )
    ans = bootstrap(z, ["A", "B"], 220, 5, 2, lambda *args: None)
    np.testing.assert_allclose(ans[["gain_pct", "lo95", "hi95"]], 50.0)


def test_cli_price(tmp_path, capsys):
    f, _ = next((f, r) for f, r in paper() if f.case == "five_train_only")
    b = f.train
    file = tmp_path / "b.csv"
    pd.DataFrame(
        dict(
            forward=b.f,
            discount=b.d,
            days=9,
            strike=b.k,
            side=np.where(b.cp == 1, "C", "P"),
            bid=b.bid,
            ask=b.ask,
        )
    ).to_csv(file, index=False)
    out = str(tmp_path / "s.json")
    main(["calibrate", "--csv", str(file), "--spot", "49800", "--output", out])
    main(["price", "--surface", out, "--days", "9", "--strike", "49800"])
    assert "local_vol" in capsys.readouterr().out


def test_quick_and_resume(tmp_path):
    d = tmp_path / "tiny"
    argv = [
        "run",
        "--mode",
        "quick",
        "--no-ah",
        "--nodes",
        "301",
        "--steps-per-day",
        "4",
        "--workers",
        "1",
        "--out",
        str(d),
        "--bootstrap",
        "100",
        "--block",
        "2",
        "--no-progress",
    ]
    main(argv)
    t = pd.read_csv(d / "monthly_metrics.csv")
    main(argv + ["--resume"])
    z = json.loads((d / "status.json").read_text())
    assert z["status"] == "complete" and z["stage"] == z["stages"] == 8
    pd.testing.assert_frame_equal(t, pd.read_csv(d / "monthly_metrics.csv"))
    with pytest.raises(SystemExit):
        main(argv + ["--seed", "42", "--resume"])
