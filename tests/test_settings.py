from slip_audio.settings import SLIP_SETTINGS


def test_slip_parameters_are_fixed() -> None:
    assert SLIP_SETTINGS.top_k == 10
    assert SLIP_SETTINGS.bank_chunk_size == 32768
    assert SLIP_SETTINGS.alpha == 0.5
    assert SLIP_SETTINGS.seed == 1234
    assert SLIP_SETTINGS.feature_layer == 9
    assert SLIP_SETTINGS.feature_revision == "cbd73bd518689ab98a9370c74165f4875ccd97d5"
