import datetime
import numpy as np

from risk_engine.inventory_simulator import simulate_fefo_inventory


def test_receipt_added_with_existing_inventory():
    start = datetime.date(2026, 11, 28)

    result = simulate_fefo_inventory(
        lots=[
            {"expiry_date": start + datetime.timedelta(days=5), "qty": 10}
        ],
        daily_demands=np.array([[5.0]]),
        horizon_start=start,
        scheduled_receipts={0: 20},
    )

    assert result.daily_closing_stock[0, 0] == 25


def test_multiple_receipts_same_day():
    start = datetime.date(2026, 11, 28)

    result = simulate_fefo_inventory(
        lots=[],
        daily_demands=np.array([[10.0]]),
        horizon_start=start,
        scheduled_receipts={
            0: [
                {"qty": 20, "expiry_date": start + datetime.timedelta(days=2)},
                {"qty": 15, "expiry_date": start + datetime.timedelta(days=5)},
            ]
        },
    )

    assert result.daily_closing_stock[0, 0] == 25


def test_expired_receipt_counted_as_spoilage():
    start = datetime.date(2026, 11, 28)

    result = simulate_fefo_inventory(
        lots=[],
        daily_demands=np.array([[0.0]]),
        horizon_start=start,
        scheduled_receipts={
            0: [{"qty": 10, "expiry_date": start}]
        },
    )

    assert result.daily_spoilage[0, 0] == 10


def test_fefo_consumes_earliest_expiry_first():
    start = datetime.date(2026, 11, 28)

    result = simulate_fefo_inventory(
        lots=[
            {"expiry_date": start + datetime.timedelta(days=1), "qty": 10},
            {"expiry_date": start + datetime.timedelta(days=5), "qty": 20},
        ],
        daily_demands=np.array([[5.0, 0.0]]),
        horizon_start=start,
    )

    # The remaining 5 units from the earliest-expiring lot
    # should expire on day 2.
    assert result.daily_spoilage[0, 1] == 5