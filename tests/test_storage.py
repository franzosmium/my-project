from unittest.mock import Mock

from storage.airtable_backend import AirtableBackend
from storage.sqlite_backend import SQLiteBackend


def test_sqlite_saves_and_reads_brand(tmp_path):
    backend = SQLiteBackend(tmp_path / "blueprint.db")
    backend.init()

    ids = backend.upsert_brands(
        [{"brand_id": "brand_001", "name": "Test Brand"}]
    )

    assert ids == {"brand_001": "brand_001"}
    brand = backend.get_brand("brand_001")
    assert brand is not None
    assert brand["name"] == "Test Brand"


def test_airtable_splits_brand_upserts_into_batches():
    api = Mock()
    table = api.table.return_value
    table.batch_upsert.side_effect = [
        {"records": [{"id": "rec001", "fields": {"external_id": "brand_001"}}]},
        {"records": [{"id": "rec011", "fields": {"external_id": "brand_011"}}]},
    ]
    backend = AirtableBackend(
        api=api,
        base_id="app_test",
        batch_delay=0,
    )
    brands = [
        {"brand_id": f"brand_{number:03d}", "name": f"Brand {number}"}
        for number in range(1, 12)
    ]

    ids = backend.upsert_brands(brands)

    api.table.assert_called_once_with("app_test", "brands")
    calls = table.batch_upsert.call_args_list
    assert [len(call.args[0]) for call in calls] == [10, 1]
    assert all(call.kwargs["key_fields"] == ["external_id"] for call in calls)
    assert ids == {"brand_001": "rec001", "brand_011": "rec011"}