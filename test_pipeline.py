from train import train


def test_training():
    model, metrics = train()
    assert metrics["roc_auc"] > 0.7
    assert hasattr(model, "predict_proba")
