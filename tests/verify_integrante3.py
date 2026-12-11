"""Pruebas automáticas de verificación para el entregable de Integrante 3.

Verifica:
  1. Formas de entrada y salida del Tabular Transformer y rango de E[q].
  2. No-fuga: el valor real de una celda oculta no influye en la salida.
  3. La pérdida de la Fase 1 se calcula solo en las celdas ocultas.
  4. El muestreador de entrenamiento es el del contrato (y la variante con bloques completos).
  5. El ensamblaje de puntajes en PyTorch coincide con `reconstruct_subscale_scores`.
  6. Identificadores y huellas de corrida.
  7. Recuperación: interrumpir y reanudar da el mismo resultado que no interrumpir.
  8. Reutilización: relanzar una corrida completa no entrena de nuevo.
  9. Protecciones: huella distinta, `force_retrain` archiva, `test` bloqueado.
 10. Formato común de predicciones y mapa de atención.

Las corridas de prueba son mínimas (CPU, pocos segundos) y se escriben en un
directorio temporal: no tocan `runs/` ni usan `test`.
"""

import json
import os
import shutil
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import DEP_IDX, ANX_IDX, STR_IDX
from src.data_pipeline import reconstruct_subscale_scores
from src.features import MASK_TOKEN, load_features
from src.masking import MASK_SCENARIOS, load_eval_masks, sample_training_masks
from src.models import (
    TabularTransformer,
    TransformerConfig,
    assemble_scores,
    expected_items,
    masked_reconstruction_loss,
)
from src.predict import attention_map, export_predictions, load_run_model, predict_logits
from src.pretrain import run_pretraining, sample_masks
from src.pretrain_analysis import mae_matrix
from src.runs import (
    PretrainConfig,
    RunDir,
    config_fingerprint,
    data_fingerprint,
    decide_action,
    list_runs,
    mae_hidden_mean,
    make_run_id,
    read_json,
)


def tiny_config(**kw) -> PretrainConfig:
    base = dict(d_model=16, n_layers=1, n_heads=2, batch_size=128, max_epochs=4, patience=10, limit_train=512)
    base.update(kw)
    return PretrainConfig(**base)


def main():
    print("=== VERIFICACIÓN INTEGRANTE 3 ===")
    torch.manual_seed(0)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = torch.device("cpu")
    val = load_features("val")
    val_masks = load_eval_masks("val")
    small = {k: v[:256] for k, v in val.items()}
    m40 = val_masks["mcar_40"][:256]

    # 1. Formas y rango de la salida
    for use_aux, n_tok in [(True, 59), (False, 42)]:
        cfg = TransformerConfig(d_model=32, n_layers=2, n_heads=4, use_aux=use_aux)
        assert cfg.n_tokens == n_tok
        model = TabularTransformer(cfg).eval()
        logits = predict_logits(model, small, m40, device)
        assert logits.shape == (256, 42, 4)
        e = expected_items(logits)
        assert e.shape == (256, 42) and float(e.min()) >= 0.0 and float(e.max()) <= 3.0
    model = TabularTransformer(TransformerConfig(d_model=32, n_layers=2, n_heads=4)).eval()
    print(f"[OK] 1. Salida (N, 42, 4), E[q] en [0, 3], 59 fichas con auxiliares y 42 sin ellas "
          f"({model.n_parameters():,} parámetros con d=32, L=2).")

    # 2. No-fuga: alterar el valor real de las celdas ocultas no cambia la salida
    for use_position in (False, True):
        mdl = TabularTransformer(TransformerConfig(d_model=32, n_layers=2, n_heads=4, use_position=use_position)).eval()
        base = predict_logits(mdl, small, m40, device)
        tampered = dict(small)
        tampered["qa"] = np.where(m40, (small["qa"] + 1) % 4, small["qa"])
        assert torch.equal(base, predict_logits(mdl, tampered, m40, device)), "Fuga: la salida depende de una celda oculta"
        # Control: alterar una celda observada sí debe cambiar la salida
        changed = dict(small)
        changed["qa"] = np.where(~m40, (small["qa"] + 1) % 4, small["qa"])
        assert not torch.equal(base, predict_logits(mdl, changed, m40, device))
        if use_position:
            # La posición Q#I de un ítem oculto tampoco debe influir
            pos = dict(small)
            pos["qi"] = np.where(m40, 1, small["qi"])
            assert torch.equal(base, predict_logits(mdl, pos, m40, device)), "Fuga de posición en celdas ocultas"
    print("[OK] 2. No-fuga: el valor real (y la posición) de las celdas ocultas no altera la salida; las observadas sí.")

    # 3. Pérdida solo en celdas ocultas
    logits = torch.randn(64, 42, 4, requires_grad=True)
    target = torch.as_tensor(small["qa"][:64])
    mask_t = torch.as_tensor(m40[:64])
    loss, _ = masked_reconstruction_loss(logits, target, mask_t)
    manual = torch.nn.functional.cross_entropy(logits[mask_t], target[mask_t])
    assert torch.allclose(loss, manual)
    loss.backward()
    assert float(logits.grad[~mask_t].abs().max()) == 0.0, "La pérdida usa celdas observadas"
    assert float(logits.grad[mask_t].abs().sum()) > 0.0
    logits2 = logits.detach().clone().requires_grad_(True)
    loss_ord, parts = masked_reconstruction_loss(logits2, target, mask_t, ordinal_lambda=0.5)
    assert torch.allclose(loss_ord, parts["ce"] + 0.5 * parts["ordinal"])
    loss_ord.backward()
    assert float(logits2.grad[~mask_t].abs().max()) == 0.0
    print("[OK] 3. La pérdida (con y sin término ordinal) solo recibe gradiente de las celdas ocultas.")

    # 4. Muestreador: contrato exacto por defecto; variante con bloques completos
    tr = load_features("train")
    qi = tr["qi"][:4096]
    a = sample_masks(4096, np.random.default_rng(7), qi, p_full_block=0.0)
    b = sample_training_masks(4096, rng=np.random.default_rng(7), qi_batch=qi)
    assert np.array_equal(a, b), "El muestreador base no coincide con el del contrato"
    blocks = [np.zeros(42, bool) for _ in range(3)]
    for blk, idx in zip(blocks, [DEP_IDX, ANX_IDX, STR_IDX]):
        blk[idx] = True

    def frac_full_block(m):
        return np.mean([any(np.array_equal(row, blk) for blk in blocks) for row in m])

    c = sample_masks(4096, np.random.default_rng(7), qi, p_full_block=0.10)
    f0, f1 = frac_full_block(a), frac_full_block(c)
    assert f0 < 0.01 and 0.07 < f1 < 0.13, (f0, f1)
    assert c.any(axis=1).all() and not c.all(axis=1).any()
    print(f"[OK] 4. Muestreador base idéntico al del contrato (bloques completos {100 * f0:.2f} %); "
          f"variante p_full_block=0.10 -> {100 * f1:.1f} %.")

    # 5. Ensamblaje de puntajes en PyTorch = función canónica en NumPy
    qa_t = torch.as_tensor(val["qa"][:512])
    mk = val_masks["dropout_k20"][:512]
    perfect = assemble_scores(qa_t, qa_t.float(), torch.as_tensor(mk)).numpy()
    assert np.allclose(perfect, val["y_scores"][:512])
    rnd = np.random.default_rng(0).uniform(0, 3, size=(512, 42)).astype(np.float32)
    got = assemble_scores(qa_t, torch.as_tensor(rnd), torch.as_tensor(mk)).numpy()
    assert np.allclose(got, reconstruct_subscale_scores(val["qa"][:512], rnd, mk), atol=1e-4)
    print("[OK] 5. assemble_scores (PyTorch) coincide con reconstruct_subscale_scores (NumPy).")

    # 6. Identificadores y huellas
    base_cfg = PretrainConfig()
    assert make_run_id(base_cfg) == "d64_L3_H4_aux1_pos0_blk0_ord0_seed42", make_run_id(base_cfg)
    assert make_run_id(PretrainConfig(use_aux=False)) == "d64_L3_H4_aux0_pos0_blk0_ord0_seed42"
    assert make_run_id(PretrainConfig(p_full_block=0.10, ordinal_lambda=0.5)) == "d64_L3_H4_aux1_pos0_blk10_ord0p5_seed42"
    assert make_run_id(PretrainConfig(lr=1e-3)).startswith("d64_L3_H4_aux1_pos0_blk0_ord0_seed42_cfg")
    hashes = data_fingerprint()
    assert set(hashes) == {"dass42_splits.npz", "eval_masks.npz", "dataset_metadata.json"}
    assert config_fingerprint(base_cfg, hashes) != config_fingerprint(PretrainConfig(seed=43), hashes)
    assert config_fingerprint(base_cfg, hashes) == config_fingerprint(PretrainConfig(), hashes)
    print("[OK] 6. run_id legible y determinista; la huella cambia con la configuración.")

    tmp = Path(tempfile.mkdtemp(prefix="verify_i3_"))
    try:
        # 7. Recuperación: corrida sin interrupción frente a corrida interrumpida y reanudada
        cfg = tiny_config()
        t0 = time.time()
        res_a = run_pretraining(cfg, runs_root=tmp / "A", device="cpu", verbose=False)
        assert res_a["action"] == "train" and res_a["state"] == "completed"
        part = run_pretraining(cfg, runs_root=tmp / "B", device="cpu", session_epochs=2, verbose=False)
        assert part["state"] == "running" and part["epoch"] == 2
        run_b = RunDir(make_run_id(cfg), tmp / "B")
        assert run_b.last.exists() and read_json(run_b.status)["state"] == "running"
        assert not run_b.is_complete()
        res_b = run_pretraining(cfg, runs_root=tmp / "B", device="cpu", verbose=False)
        assert res_b["action"] == "resume" and res_b["state"] == "completed"
        sa, sb = res_a["metrics"]["summary"], res_b["metrics"]["summary"]
        for k in sa:
            assert abs(sa[k] - sb[k]) < 1e-6, f"Reanudar cambió {k}: {sa[k]} frente a {sb[k]}"
        run_a = RunDir(make_run_id(cfg), tmp / "A")
        wa = torch.load(run_a.best, weights_only=True)["model_state"]
        wb = torch.load(run_b.best, weights_only=True)["model_state"]
        assert all(torch.equal(wa[k], wb[k]) for k in wa), "Los pesos tras reanudar difieren"
        ha = [h["val_ce_mean"] for h in map(eval_json, run_a.history.read_text().splitlines())]
        hb = [h["val_ce_mean"] for h in map(eval_json, run_b.history.read_text().splitlines())]
        assert len(ha) == len(hb) == 4 and np.allclose(ha, hb, atol=1e-7)
        print(f"[OK] 7. Interrumpir en la época 2 y reanudar reproduce la corrida sin interrupción "
              f"(pesos idénticos, CE val {sa['ce_mean']:.4f}; {time.time() - t0:.0f} s).")

        # 8. Reutilización: relanzar una corrida completa no entrena
        mtimes = {p: p.stat().st_mtime_ns for p in [run_a.best, run_a.last, run_a.val_metrics, run_a.history]}
        res_a2 = run_pretraining(cfg, runs_root=tmp / "A", device="cpu", verbose=False)
        assert res_a2["action"] == "load"
        assert res_a2["metrics"]["summary"] == read_json(run_a.val_metrics)["summary"]
        assert all(p.stat().st_mtime_ns == t for p, t in mtimes.items()), "Se reescribieron artefactos"
        ck = torch.load(run_a.last, weights_only=True)
        assert {"model_state", "optimizer_state", "state", "rng", "fingerprint"} <= set(ck)
        assert {"python", "torch_cpu", "mask_rng", "order_generator"} <= set(ck["rng"])
        for f in [run_a.config, run_a.status, run_a.environment, run_a.log, run_a.preds_val]:
            assert f.exists() and f.stat().st_size > 0, f"Falta {f.name}"
        assert (tmp / "A" / "INDEX.md").exists()
        print("[OK] 8. Una corrida completa se carga sin reentrenar y conserva todos sus artefactos.")

        # 9. Protecciones
        cfg_json = read_json(run_a.config)
        assert cfg_json["data_sha256"] == hashes and cfg_json["fingerprint"] == config_fingerprint(cfg, hashes)
        try:
            decide_action(run_a, "huella-distinta")
            raise AssertionError("Debió rechazar una huella distinta")
        except RuntimeError:
            pass
        one = tiny_config(max_epochs=1)
        run_pretraining(one, runs_root=tmp / "C", device="cpu", verbose=False)
        res_f = run_pretraining(one, runs_root=tmp / "C", device="cpu", force_retrain=True, verbose=False)
        archived = list((tmp / "C" / "_archive").iterdir())
        assert res_f["action"] == "train" and len(archived) == 1
        assert (archived[0] / "checkpoints" / "best.pt").exists(), "force_retrain borró la corrida anterior"
        try:
            export_predictions(run_a.root, split="test")
            raise AssertionError("Debió bloquear la exportación sobre test")
        except PermissionError:
            pass
        print("[OK] 9. Huella distinta rechazada; force_retrain archiva sin borrar; exportar sobre test está bloqueado.")

        # 10. Formato común de predicciones y mapa de atención
        with np.load(run_a.preds_val) as z:
            assert set(z.files) == set(MASK_SCENARIOS) | {"orig_row_id"}
            assert np.array_equal(z["orig_row_id"], val["orig_row_id"])
            metrics = read_json(run_a.val_metrics)
            for name in MASK_SCENARIOS:
                p = z[name].astype(np.float32)
                assert p.shape == val["qa"].shape and p.min() >= 0.0 and p.max() <= 3.0
                assert (p[~val_masks[name]] == 0).all()
                mae = np.abs(reconstruct_subscale_scores(val["qa"], p, val_masks[name]) - val["y_scores"]).mean(axis=0)
                assert np.allclose(mae, metrics["scenarios"][name]["mae"], atol=5e-3), name
        loaded, info = load_run_model(run_a.root, device)
        assert info["epoch"] == metrics["best_epoch"]
        att = attention_map(loaded, small, m40)
        assert att.shape == (59, 59) and np.allclose(att.sum(axis=1), 1.0, atol=1e-4)
        print("[OK] 10. preds_val.npz reproduce las métricas guardadas; mapa de atención (59, 59) con filas que suman 1.")

        # 11. Robustez de la persistencia
        # (a) Corte entre la escritura de best.pt y la de last.pt: best.pt queda adelantado o falta.
        for caso, danar in [("adelantado", lambda f: torch.save({**torch.load(f, weights_only=True), "epoch": 99}, f)),
                            ("ausente", lambda f: f.unlink())]:
            root = tmp / f"D_{caso}"
            run_pretraining(cfg, runs_root=root, device="cpu", session_epochs=2, verbose=False)
            run_d = RunDir(make_run_id(cfg), root)
            assert torch.load(run_d.last, weights_only=True)["best"]["epoch"] == read_json(run_d.status)["best_epoch"]
            danar(run_d.best)
            res_d = run_pretraining(cfg, runs_root=root, device="cpu", verbose=False)
            assert res_d["action"] == "resume" and res_d["state"] == "completed"
            wd = torch.load(run_d.best, weights_only=True)["model_state"]
            assert all(torch.equal(wa[k], wd[k]) for k in wa), f"best.pt {caso}: los pesos finales difieren"
        # (b) Una corrida bloqueada por otro proceso vivo no se toma ni se archiva.
        run_c = RunDir(make_run_id(one), tmp / "C")
        run_c.lock.write_text(json.dumps({"pid": os.getppid(), "host": socket.gethostname(), "time": 0}))
        for kwargs in [{}, {"force_retrain": True}]:
            try:
                run_pretraining(tiny_config(max_epochs=1, seed=7) if not kwargs else one,
                                runs_root=tmp / "C", device="cpu", verbose=False, **kwargs)
                if kwargs:
                    raise AssertionError("force_retrain archivó una corrida bloqueada por otro proceso")
            except RuntimeError:
                assert kwargs, "Una corrida distinta no debió verse afectada por el bloqueo"
        assert len(list((tmp / "C" / "_archive").iterdir())) == 1 and run_c.best.exists()
        run_c.lock.unlink()
        # (c) El MAE del índice promedia solo las celdas con ítems ocultos (30 de 36).
        esc = metrics["scenarios"]
        celdas = [esc[n]["mae"][k] for n in MASK_SCENARIOS for k, idx in enumerate([DEP_IDX, ANX_IDX, STR_IDX])
                  if val_masks[n][:, idx].any()]
        assert len(celdas) == 30 and abs(mae_hidden_mean(esc) - float(np.mean(celdas))) < 1e-12
        assert abs(float(np.nanmean(mae_matrix([run_a.root]))) - mae_hidden_mean(esc)) < 1e-12
        fila = [r for r in list_runs(tmp / "A") if r["run_id"] == run_a.run_id][0]
        assert abs(fila["val_mae_mean"] - mae_hidden_mean(esc)) < 1e-12 and fila["val_mae_mean"] > metrics["summary"]["mae_mean"]
        # (d) Reanudación en GPU, solo si hay una disponible (los estados aleatorios se restauran desde CPU).
        gpu_txt = "sin GPU en esta máquina, reanudación en GPU no comprobada"
        if torch.cuda.is_available():
            part_g = run_pretraining(cfg, runs_root=tmp / "G", device="cuda", session_epochs=2, verbose=False)
            assert part_g["state"] == "running"
            res_g = run_pretraining(cfg, runs_root=tmp / "G", device="cuda", verbose=False)
            assert res_g["action"] == "resume" and res_g["state"] == "completed"
            run_g = RunDir(make_run_id(cfg), tmp / "G")
            assert torch.load(run_g.best, map_location="cpu", weights_only=True)["epoch"] == res_g["metrics"]["best_epoch"]
            dif = abs(res_g["metrics"]["summary"]["ce_mean"] - sa["ce_mean"])
            gpu_txt = f"reanudación en GPU completada (CE val difiere de la de CPU en {dif:.1e})"
        print("[OK] 11. best.pt se rehace desde last.pt tras un corte; el bloqueo de otro proceso se respeta; "
              f"el MAE del índice excluye las celdas sin ítems ocultos; {gpu_txt}.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n>>> TODAS LAS PRUEBAS DE INTEGRANTE 3 PASARON CON ÉXITO <<<")


def eval_json(line: str):
    import json

    return json.loads(line)


if __name__ == "__main__":
    main()
