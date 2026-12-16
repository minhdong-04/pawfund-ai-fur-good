"""Generate deterministic synthetic users, shelters, donations, events, and demo pets."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pawfund.features import estimate_monthly_care_usd


def _build_shelters() -> list[dict[str, object]]:
    return [
        {"id": "shelter-selangor-01", "name": "Selangor Paws Sanctuary", "state": "Selangor", "state_id": 41326, "verified": 1},
        {"id": "shelter-kl-02", "name": "Kuala Lumpur Furry Haven", "state": "Kuala Lumpur", "state_id": 41401, "verified": 1},
        {"id": "shelter-penang-03", "name": "Penang Stray Care Collective", "state": "Pulau Pinang", "state_id": 41327, "verified": 1},
        {"id": "shelter-johor-04", "name": "Johor Second Chance Shelter", "state": "Johor", "state_id": 41336, "verified": 1},
        {"id": "shelter-perak-05", "name": "Ipoh Whiskers & Tails", "state": "Perak", "state_id": 41330, "verified": 1},
        {"id": "shelter-melaka-06", "name": "Melaka Heritage Rescue", "state": "Melaka", "state_id": 41324, "verified": 1},
    ]


def _build_demo_pets(shelters: list[dict[str, object]], seed: int) -> dict[str, object]:
    # Curated synthetic profiles referencing local SVG illustrations only.
    specs = [
        ("demo-dog-1", "Kopi", 1, 72, 307, 0, 1, 2, 0, 0, 2, 1, 1, 1, 1, 2, 0, 0.86, 68.0, 24000, 14500, "Senior golden-brown mixed-breed boy who loves calm afternoon walks and gentle belly rubs."),
        ("demo-cat-1", "Mochi", 2, 60, 266, 0, 2, 5, 7, 0, 2, 2, 1, 1, 1, 1, 1, 0.82, 71.5, 18000, 11000, "Affectionate senior cream tabby who greets shelter volunteers every morning at the window."),
        ("demo-dog-2", "Biscuit", 1, 48, 307, 218, 2, 3, 7, 0, 3, 2, 1, 1, 2, 2, 0, 0.89, 59.0, 32000, 19500, "Recovering from a minor hind-leg sprain, Biscuit is cheerful, housetrained, and great with quiet homes."),
        ("demo-cat-2", "Soya", 2, 84, 266, 265, 2, 1, 7, 0, 2, 1, 1, 1, 1, 1, 1, 0.84, 64.2, 20000, 9000, "Gentle tuxedo cat who has waited over four months for a forever lap and sunny balcony."),
        ("demo-dog-3", "Milo", 1, 30, 307, 0, 1, 1, 2, 0, 2, 1, 1, 1, 1, 1, 0, 0.74, 73.1, 18000, 12000, "Playful, vaccinated local pup who knows sit and paw and gets along well with other dogs."),
        ("demo-cat-3", "Nori", 2, 36, 299, 0, 2, 1, 6, 0, 2, 1, 1, 1, 1, 2, 0, 0.79, 66.8, 21000, 6500, "Shy silver tabby recovering from dental care; thrives in patient indoor households."),
        ("demo-dog-4", "Pandan", 1, 96, 307, 109, 1, 2, 6, 0, 3, 2, 1, 1, 1, 2, 0, 0.91, 62.4, 30000, 21500, "Eight-year-old gentle giant with soft eyes and a calm temperament, ideal for relaxed families."),
        ("demo-cat-4", "Teh Tarik", 2, 24, 266, 0, 1, 2, 4, 0, 2, 1, 1, 1, 1, 1, 0, 0.69, 77.0, 15000, 10500, "Curious ginger-and-cream boy who loves feather toys and naps beside laptops."),
        ("demo-dog-5", "Tofu", 1, 18, 307, 0, 2, 7, 5, 0, 2, 2, 1, 1, 1, 1, 0, 0.65, 79.4, 16000, 8000, "Bright young mixed-breed girl learning leash manners and eager for weekend park walks."),
        ("demo-cat-5", "Cendol", 2, 54, 265, 0, 1, 6, 7, 0, 2, 2, 1, 1, 1, 2, 0, 0.81, 63.5, 22000, 13000, "Calm gray medium-hair cat on a sensitive-stomach diet who enjoys quiet evening brushing."),
        ("demo-dog-6", "Laksa", 1, 66, 307, 0, 2, 3, 2, 0, 2, 1, 1, 1, 1, 3, 0, 0.93, 60.8, 38000, 16000, "Sweet long-term resident receiving ongoing arthritis physiotherapy and daily mobility walks."),
        ("demo-cat-6", "Kaya", 2, 10, 266, 0, 2, 4, 7, 0, 1, 1, 1, 1, 2, 1, 0, 0.58, 82.3, 14000, 9800, "Friendly young ginger tabby vaccinated and ready for adoption into a caring indoor home."),
    ]

    campaigns: list[dict[str, object]] = []
    for idx, row in enumerate(specs):
        (
            cid,
            name,
            species,
            age_months,
            breed1,
            breed2,
            gender,
            color1,
            color2,
            color3,
            maturity_size,
            fur_length,
            vaccinated,
            dewormed,
            sterilized,
            health,
            fee,
            risk_score,
            pawpularity_score,
            goal_cents,
            raised_cents,
            description,
        ) = row
        shelter = shelters[idx % len(shelters)]
        svg_idx = (idx // 2) + 1
        img_prefix = "dog" if species == 1 else "cat"
        care_usd = estimate_monthly_care_usd(species, age_months, health)
        campaigns.append(
            {
                "id": cid,
                "pet_name": name,
                "species": species,
                "age_months": age_months,
                "breed1": breed1,
                "breed2": breed2,
                "gender": gender,
                "color1": color1,
                "color2": color2,
                "color3": color3,
                "maturity_size": maturity_size,
                "fur_length": fur_length,
                "vaccinated": vaccinated,
                "dewormed": dewormed,
                "sterilized": sterilized,
                "health": health,
                "quantity": 1,
                "fee": fee,
                "state": shelter["state_id"],
                "state_name": shelter["state"],
                "video_amt": 0,
                "photo_amt": 2,
                "shelter_id": shelter["id"],
                "shelter_name": shelter["name"],
                "image_url": f"/pets/{img_prefix}-{svg_idx}.svg",
                "pawpularity_score": pawpularity_score,
                "risk_score": risk_score,
                "estimated_monthly_care_usd": care_usd,
                "goal_cents": goal_cents,
                "raised_cents": raised_cents,
                "description": description,
                "is_synthetic": True,
            }
        )

    return {
        "is_synthetic": True,
        "seed": seed,
        "shelters": shelters,
        "campaigns": campaigns,
    }


def generate_synthetic_data(
    seed: int = 42,
    out_dir: Path = Path("data/synthetic"),
    demo_out: Path = Path("web/public/data/demo_pets.json"),
) -> dict[str, int]:
    """Generate deterministic synthetic CSV datasets and curated demo JSON."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_out.parent.mkdir(parents=True, exist_ok=True)

    shelters = _build_shelters()
    with (out_dir / "shelters.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["id", "name", "state", "state_id", "verified"])
        writer.writeheader()
        writer.writerows(shelters)

    # Generate 240 synthetic users (including 36 bot-linked accounts).
    users: list[dict[str, object]] = []
    roles = ["donor", "rescuer", "adopter"]
    for i in range(240):
        is_bot_acct = 1 if i >= 204 else 0
        shelter = shelters[i % len(shelters)]
        users.append(
            {
                "user_id": f"user_{i:04d}",
                "role": "donor" if is_bot_acct else roles[int(rng.choice([0, 0, 1, 2]))],
                "state": shelter["state"],
                "day_offset": int(rng.integers(0, 30)),
                "is_bot_account": is_bot_acct,
            }
        )
    with (out_dir / "users.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["user_id", "role", "state", "day_offset", "is_bot_account"]
        )
        writer.writeheader()
        writer.writerows(users)

    # Generate 360 synthetic donations.
    donations: list[dict[str, object]] = []
    flow_types = ["sponsor_onetime", "sponsor_monthly", "pro_pack"]
    for i in range(360):
        user = users[int(rng.integers(0, 204))]
        shelter = shelters[int(rng.integers(0, len(shelters)))]
        flow = flow_types[int(rng.choice([0, 0, 1, 2]))]
        amount_cents = int(rng.choice([300, 500, 1000, 1500, 2500, 5000]))
        fee_cents = int(round(amount_cents * 0.029)) + 30
        donations.append(
            {
                "donation_id": f"don_{i:05d}",
                "user_id": user["user_id"],
                "shelter_id": shelter["id"],
                "flow_type": flow,
                "amount_cents": amount_cents,
                "fee_cents": fee_cents,
                "net_cents": amount_cents - fee_cents,
                "status": "simulated_paid",
                "day_offset": int(rng.integers(0, 30)),
            }
        )
    with (out_dir / "donations.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "donation_id",
                "user_id",
                "shelter_id",
                "flow_type",
                "amount_cents",
                "fee_cents",
                "net_cents",
                "status",
                "day_offset",
            ],
        )
        writer.writeheader()
        writer.writerows(donations)

    # Generate ~2,000 events across 400 sessions (~15% bot sessions = 60 bot, 340 human).
    n_sessions = 400
    n_bot_sessions = 60
    session_labels = np.array([1] * n_bot_sessions + [0] * (n_sessions - n_bot_sessions))
    rng.shuffle(session_labels)

    events: list[dict[str, object]] = []
    event_counter = 0
    bot_device_pool = [f"dev_bot_{k:02d}" for k in range(8)]
    event_types = ["view_campaign", "score_photo", "score_profile", "checkout_attempt"]

    for sess_idx, is_bot in enumerate(session_labels):
        sess_id = f"sess_{sess_idx:04d}"
        base_ts = int(rng.integers(0, 25 * 86400))

        if int(is_bot) == 1:
            mode = int(sess_idx % 3)
            actor = f"acct_bot_{sess_idx:04d}"
            # mode 0: velocity burst; mode 1: shared device farm; mode 2: micro card-testing burst
            if mode == 1:
                device = bot_device_pool[sess_idx % len(bot_device_pool)]
                n_ev = int(rng.integers(5, 9))
                span_sec = int(rng.integers(15, 60))
            elif mode == 2:
                device = f"dev_card_{sess_idx:04d}"
                n_ev = int(rng.integers(6, 10))
                span_sec = int(rng.integers(10, 45))
            else:
                device = f"dev_vel_{sess_idx:04d}"
                n_ev = int(rng.integers(8, 14))
                span_sec = int(rng.integers(5, 16))

            offsets = np.sort(rng.integers(0, max(2, span_sec), size=n_ev))
            for step, off in enumerate(offsets):
                if mode == 2:
                    ev_type = "checkout_attempt" if step > 0 else "view_campaign"
                    amount = int(rng.choice([100, 150, 200])) if ev_type == "checkout_attempt" else 0
                    card_status = "fail" if (ev_type == "checkout_attempt" and rng.random() < 0.85) else "ok"
                else:
                    ev_type = str(rng.choice(event_types))
                    amount = int(rng.choice([100, 200])) if ev_type == "checkout_attempt" else 0
                    card_status = "fail" if (ev_type == "checkout_attempt" and rng.random() < 0.6) else "ok"

                events.append(
                    {
                        "event_id": f"ev_{event_counter:05d}",
                        "session_id": sess_id,
                        "actor_hash": actor,
                        "device_hash": device,
                        "event_type": ev_type,
                        "timestamp_sec": int(base_ts + int(off)),
                        "amount_cents": amount,
                        "card_status": card_status,
                        "is_bot": 1,
                    }
                )
                event_counter += 1
        else:
            actor = f"acct_hum_{sess_idx:04d}"
            # Occasional shared household device (at most 2 accounts on same device)
            device = f"dev_hum_{sess_idx // 2 if sess_idx % 7 == 0 else sess_idx:04d}"
            n_ev = int(rng.integers(3, 7))
            span_sec = int(rng.integers(60, 420))
            offsets = np.sort(rng.integers(0, span_sec, size=n_ev))
            for step, off in enumerate(offsets):
                if step == n_ev - 1 and rng.random() < 0.35:
                    ev_type = "checkout_attempt"
                    amount = int(rng.choice([300, 500, 1000, 1500, 2500]))
                    card_status = "fail" if rng.random() < 0.04 else "ok"
                else:
                    ev_type = str(rng.choice(["view_campaign", "score_photo", "score_profile"]))
                    amount = 0
                    card_status = "ok"

                events.append(
                    {
                        "event_id": f"ev_{event_counter:05d}",
                        "session_id": sess_id,
                        "actor_hash": actor,
                        "device_hash": device,
                        "event_type": ev_type,
                        "timestamp_sec": int(base_ts + int(off)),
                        "amount_cents": amount,
                        "card_status": card_status,
                        "is_bot": 0,
                    }
                )
                event_counter += 1

    with (out_dir / "events.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "event_id",
                "session_id",
                "actor_hash",
                "device_hash",
                "event_type",
                "timestamp_sec",
                "amount_cents",
                "card_status",
                "is_bot",
            ],
        )
        writer.writeheader()
        writer.writerows(events)

    demo_payload = _build_demo_pets(shelters, seed=seed)
    with demo_out.open("w", encoding="utf-8") as fh:
        json.dump(demo_payload, fh, indent=2)

    return {
        "shelters": len(shelters),
        "users": len(users),
        "donations": len(donations),
        "events": len(events),
        "sessions": n_sessions,
        "demo_campaigns": len(demo_payload["campaigns"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic PawFund data.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--demo-out", type=Path, default=Path("web/public/data/demo_pets.json"))
    args = parser.parse_args()

    summary = generate_synthetic_data(seed=args.seed, out_dir=args.out_dir, demo_out=args.demo_out)
    print(json.dumps({"seed": args.seed, **summary}))


if __name__ == "__main__":
    main()
