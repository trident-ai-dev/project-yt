from ytv2 import pipeline


class _FakeRetrieval:
    @staticmethod
    def _sfx_query_variants(query):
        return [query, "catalog synonym one", "catalog synonym two", "generic descriptor"]


def test_final_sfx_prefetch_warms_exact_and_one_catalog_variant_only():
    selected = pipeline._final_recovery_prefetch_variants(
        "sfx", "hollow tree trunk knocking", retrieval_module=_FakeRetrieval
    )
    assert selected == ["hollow tree trunk knocking", "catalog synonym one"]


def test_final_sfx_prefetch_keeps_exact_query_first_and_deduplicates():
    class DuplicateRetrieval:
        @staticmethod
        def _sfx_query_variants(query):
            return [query.upper(), "  second variant  ", "third variant"]

    selected = pipeline._final_recovery_prefetch_variants(
        "sfx", "Exact Cue", retrieval_module=DuplicateRetrieval
    )
    assert selected == ["Exact Cue", "second variant"]


def test_final_video_prefetch_is_bounded_but_uses_recovery_variants(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "_video_recovery_query_variants",
        lambda query, style, directive, limit: [
            query, "wide establishing shot", "detail shot", "night exterior", "extra fifth"
        ],
    )
    selected = pipeline._final_recovery_prefetch_variants(
        "video", "dark forest at night", "horror", {"mood": "suspense"}
    )
    assert selected == [
        "dark forest at night", "wide establishing shot", "detail shot"
    ]


def test_final_prefetch_ignores_unsupported_kind_and_empty_query():
    assert pipeline._final_recovery_prefetch_variants("music", "dark score") == []
    assert pipeline._final_recovery_prefetch_variants("sfx", "   ") == []
