"""Synthetic reference corpus and leakage-safe partitions for classifier V2.

Every example in this module is explicitly synthetic and hand-authored from
realistic receipt language. It is training/evaluation material, not a sample of
real customer receipts. No merchant-to-category lookup is used at inference:
merchant text is only one low-weight feature alongside item descriptions and
receipt context.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from .database import CATEGORIES


RANDOM_SEED = 17
ORIGINAL_VERSION = "v2-original-1"
AUGMENTATION_VERSION = "v2-augmented-1"


@dataclass(frozen=True)
class Example:
    """One original receipt-like description and its audit metadata."""

    text: str
    category: str
    group: str
    merchant: str
    items: tuple[str, ...]
    synthetic: bool = True
    augmented: bool = False


@dataclass(frozen=True)
class DatasetSplit:
    train: tuple[Example, ...]
    validation: tuple[Example, ...]
    test: tuple[Example, ...]

    @property
    def all_examples(self) -> tuple[Example, ...]:
        return self.train + self.validation + self.test


# Each entry consists of hand-authored item bundles. Merchants are deliberately
# varied and sometimes shared across categories so that item evidence, not a
# memorized merchant map, drives the model.
_CATEGORY_SEEDS: dict[str, dict[str, Any]] = {
    "Groceries": {
        "merchants": [
            "Green Basket Market", "Hillcrest Produce", "Sunrise Foods", "Corner Grocer",
            "Riverside Market", "Fresh Field Store", "Neighborhood Food Mart", "Harvest Lane",
        ],
        "item_sets": [
            ("milk", "brown eggs", "whole wheat bread", "bananas"),
            ("tomatoes", "onions", "potatoes", "cucumbers"),
            ("breakfast cereal", "peanut butter", "jelly", "oatmeal"),
            ("greek yogurt", "blueberries", "granola", "honey"),
            ("pasta", "tomato sauce", "parmesan", "garlic"),
            ("cheddar cheese", "butter", "orange juice", "cereal"),
            ("apples", "carrots", "spinach", "avocado"),
            ("flour", "sugar", "baking powder", "vanilla"),
            ("frozen vegetables", "tofu", "soy sauce", "noodles"),
            ("coffee beans", "tea bags", "oat milk", "biscuits"),
        ],
        "contexts": ["weekly grocery shop", "pantry restock", "fresh produce and dairy", "food market purchase"],
    },
    "Clothing & Apparel": {
        "merchants": [
            "URBAN STYLE", "Thread & Fit", "Northside Outfitters", "Loom & Lane",
            "Denim Depot", "City Wardrobe", "The Shirt Place", "Trailwear Shop",
        ],
        "item_sets": [
            ("cotton t-shirt", "slim fit jeans", "leather belt"),
            ("wool sweater", "chino trousers", "wool socks"),
            ("summer dress", "sandals", "sun hat"),
            ("running shoes", "athletic shorts", "sports socks"),
            ("winter jacket", "scarf", "gloves"),
            ("formal shirt", "tie", "dress trousers"),
            ("cardigan", "tank top", "leggings"),
            ("denim jacket", "hoodie", "cargo pants"),
            ("blouse", "skirt", "tights"),
            ("swim trunks", "flip flops", "beach towel"),
        ],
        "contexts": ["apparel purchase", "seasonal clothing", "wearable items", "new wardrobe pieces"],
    },
    "Food & Dining": {
        "merchants": [
            "Domino's Pizza", "Corner Cafe", "Green Spoon Bistro", "Noodle House",
            "Sunrise Diner", "Taco Yard", "Curry Kitchen", "Bakery on Main",
        ],
        "item_sets": [
            ("pepperoni pizza", "garlic bread", "soda"),
            ("cafe latte", "cappuccino", "chocolate croissant"),
            ("pad thai", "spring rolls", "jasmine tea"),
            ("ramen bowl", "gyoza", "iced tea"),
            ("burrito", "tacos", "guacamole"),
            ("chicken curry", "naan", "mango lassi"),
            ("croissant", "espresso", "fruit tart"),
            ("caesar salad", "soup", "iced tea"),
            ("cheeseburger", "fries", "milkshake"),
            ("sushi roll", "miso soup", "green tea"),
        ],
        "contexts": ["dine-in meal", "takeout order", "restaurant bill", "cafe lunch"],
    },
    "Electronics": {
        "merchants": [
            "Circuit Corner", "Pixel Plaza", "Byte Supply", "Northstar Electronics",
            "Device Depot", "Signal Shop", "Tech Avenue", "Gadget Gallery",
        ],
        "item_sets": [
            ("wireless headphones", "usb c charging cable", "phone case"),
            ("laptop stand", "bluetooth mouse", "keyboard"),
            ("usb hub", "hdmi cable", "power adapter"),
            ("smartwatch", "screen protector", "charging dock"),
            ("portable speaker", "aux cable", "battery pack"),
            ("webcam", "microphone", "tripod"),
            ("ssd drive", "memory card", "card reader"),
            ("tablet", "stylus", "protective cover"),
            ("monitor", "display cable", "desk mount"),
            ("router", "ethernet cable", "network switch"),
        ],
        "contexts": ["electronics purchase", "device accessories", "computer parts", "digital gear"],
    },
    "Healthcare & Pharmacy": {
        "merchants": [
            "Cedar Pharmacy", "Wellness Clinic", "Parkside Dental", "Family Care Center",
            "Westside Pharmacy", "Clearview Optics", "Care Point Medical", "Riverside Pharmacy",
        ],
        "item_sets": [
            ("prescription medication", "vitamin d", "bandages"),
            ("doctor consultation", "blood test", "copay"),
            ("dental cleaning", "fluoride treatment", "dental x-ray"),
            ("ibuprofen", "cold medicine", "thermometer"),
            ("eye exam", "contact lenses", "lens solution"),
            ("vaccination", "syringe", "medical supplies"),
            ("physiotherapy session", "rehabilitation", "support brace"),
            ("allergy medicine", "nasal spray", "antihistamine"),
            ("prescription refill", "insulin", "test strips"),
            ("first aid kit", "gauze", "disinfectant"),
        ],
        "contexts": ["pharmacy purchase", "medical visit", "healthcare bill", "clinic payment"],
    },
    "Transportation": {
        "merchants": [
            "Metro Transit", "City Cab Co", "RideWay", "Union Station",
            "Bus Lines", "Airport Shuttle", "ParkRight Garage", "RailCommute",
        ],
        "item_sets": [
            ("bus pass", "subway fare", "transfer ticket"),
            ("taxi ride", "dropoff charge", "waiting time"),
            ("train ticket", "platform ticket", "seat reservation"),
            ("rideshare trip", "pickup fee", "dropoff charge"),
            ("metro card reload", "bus fare", "transit ticket"),
            ("parking garage", "hourly parking", "exit fee"),
            ("toll road", "bridge toll", "lane fee"),
            ("commuter rail", "monthly pass", "station fee"),
            ("ferry ticket", "deck passage", "terminal fee"),
            ("city bus ticket", "transfer pass", "depot fee"),
        ],
        "contexts": ["public transport", "commute expense", "local trip", "transit payment"],
    },
    "Fuel": {
        "merchants": [
            "Shell Station", "Valley Fuel", "Highway Stop", "PetroMart",
            "Fuel City", "Fuel stop", "Roadside Energy", "Mile Marker Fuel",
        ],
        "item_sets": [
            ("unleaded gasoline", "fuel pump", "car wash"),
            ("diesel fuel", "premium fuel", "windshield fluid"),
            ("petrol fill up", "oil change", "air fill"),
            ("gasoline", "fuel additive", "tire gauge"),
            ("regular unleaded", "car wash", "tire air"),
            ("diesel", "fuel card fee", "lubricant"),
            ("premium gasoline", "fuel up", "octane booster"),
            ("petrol", "engine oil", "washer fluid"),
            ("unleaded fuel", "fuel filter", "air freshener"),
            ("gas fill", "tire pressure check", "car vacuum"),
        ],
        "contexts": ["fuel purchase", "gas station receipt", "vehicle refuel", "petrol fill"],
    },
    "Entertainment": {
        "merchants": [
            "Grand Cinema", "Stage & Screen", "Arcade Central", "Riverfront Theater",
            "Game Vault", "City Museum", "Music Hall", "Fun Park",
        ],
        "item_sets": [
            ("movie tickets", "popcorn", "soda"),
            ("concert ticket", "venue fee", "program book"),
            ("streaming subscription", "movie rental", "service fee"),
            ("theater play", "balcony seat", "intermission drink"),
            ("bowling game", "shoe rental", "arcade tokens"),
            ("museum admission", "gallery ticket", "audio guide"),
            ("video game download", "season pass", "in-game credits"),
            ("theme park ticket", "ride pass", "festival food"),
            ("live comedy show", "drink", "ticket fee"),
            ("escape room admission", "arcade tokens", "snack combo"),
        ],
        "contexts": ["entertainment expense", "weekend activity", "leisure tickets", "night out"],
    },
    "Shopping & Lifestyle": {
        "merchants": [
            "Home & Living", "Market Lane", "The Gift Loft", "Studio Home",
            "City Living Store", "Garden Nook", "Household Hub", "Lifestyle Outlet",
        ],
        "item_sets": [
            ("ceramic vase", "candle set", "throw pillow"),
            ("kitchenware", "cutting board", "storage jars"),
            ("home decor", "wall art", "table lamp"),
            ("gardening tools", "flower pot", "soil mix"),
            ("bed sheets", "bath towels", "laundry basket"),
            ("gift box", "greeting card", "ribbon"),
            ("wrapping paper", "gift bag", "tissue pack"),
            ("picture frame", "photo album", "desk organizer"),
            ("cookware set", "utensil holder", "napkin rings"),
            ("bath mat", "shower curtain", "soap dispenser"),
        ],
        "contexts": ["lifestyle purchase", "home goods", "retail shopping", "household items"],
    },
    "Utilities & Bills": {
        "merchants": [
            "City Power", "Water Works", "Broadband Co", "Mobile Network",
            "Gas & Heat", "Waste Services", "Cable TV", "City Council Utilities",
        ],
        "item_sets": [
            ("electricity bill", "power usage", "monthly charge"),
            ("water bill", "sewer charge", "service fee"),
            ("internet plan", "broadband fee", "router rental"),
            ("mobile phone bill", "cellular plan", "data charge"),
            ("natural gas bill", "heating charge", "meter fee"),
            ("trash collection", "recycling fee", "bin rental"),
            ("cable bill", "channel package", "equipment rental"),
            ("property insurance", "premium payment", "policy fee"),
            ("electric meter", "energy tax", "connection fee"),
            ("landline bill", "long distance call", "line rental"),
        ],
        "contexts": ["monthly utility bill", "service invoice", "recurring payment", "utility statement"],
    },
    "Education": {
        "merchants": [
            "Campus Bookstore", "Learning Center", "North University", "Tutor Point",
            "School Supply Co", "Open Learning", "Exam Services", "College Union",
        ],
        "item_sets": [
            ("textbook", "course reader", "study guide"),
            ("tuition payment", "semester fee", "registration charge"),
            ("notebooks", "pencils", "folders"),
            ("online course", "video lessons", "assignment fee"),
            ("tutoring session", "practice workbook", "lesson materials"),
            ("exam registration", "test fee", "identification badge"),
            ("laboratory manual", "calculator", "safety goggles"),
            ("language class", "audio cd", "phrasebook"),
            ("student membership", "library fine", "printing credit"),
            ("workshop materials", "training manual", "certificate fee"),
        ],
        "contexts": ["education expense", "school purchase", "course materials", "learning payment"],
    },
    "Travel": {
        "merchants": [
            "Skyline Airlines", "Harbor Hotel", "Travel Nest", "Cloud Resorts",
            "Rail Adventures", "Coast Tours", "Airport Lodge", "Voyage Bureau",
        ],
        "item_sets": [
            ("airline ticket", "seat selection", "baggage fee"),
            ("hotel room", "overnight stay", "resort fee"),
            ("flight booking", "hotel reservation", "resort breakfast"),
            ("vacation package", "tour guide", "entry pass"),
            ("tour package", "excursion ticket", "guide fee"),
            ("cruise booking", "cabin upgrade", "port fee"),
            ("holiday cottage", "cleaning fee", "linen rental"),
            ("vacation rental", "booking deposit", "key handover"),
            ("flight change fee", "airfare", "meal voucher"),
            ("cruise deposit", "shore excursion", "cabin steward tip"),
        ],
        "contexts": ["travel booking", "holiday accommodation", "trip expense", "journey payment"],
    },
    "Personal Care": {
        "merchants": [
            "Care & Glow", "Barber Studio", "Pure Skin Shop", "Hair & Co",
            "Wellbeing Store", "Fresh Look Salon", "Daily Grooming", "Spa Lane",
        ],
        "item_sets": [
            ("shampoo", "conditioner", "hair mask"),
            ("haircut", "beard trim", "styling gel"),
            ("face wash", "moisturizer", "sunscreen"),
            ("razor blades", "shaving cream", "aftershave"),
            ("body lotion", "soap bar", "bath sponge"),
            ("nail polish", "manicure kit", "cuticle oil"),
            ("perfume", "deodorant", "talcum powder"),
            ("shampoo treatment", "hair styling", "scalp massage"),
            ("body wash", "loofah", "foot scrub"),
            ("makeup remover", "face serum", "cosmetic pads"),
        ],
        "contexts": ["personal care purchase", "grooming service", "self care items", "salon visit"],
    },
    "Other": {
        "merchants": [
            "Parcel Point", "Community Center", "Fix It Shop", "City Services",
            "Post Office", "Charity Drive", "Local Repairs", "Admin Desk",
        ],
        "item_sets": [
            ("postage stamps", "parcel shipping", "packaging box"),
            ("donation", "charity contribution", "receipt copy"),
            ("repair service", "labor charge", "replacement part"),
            ("document processing", "service fee", "copy charge"),
            ("dry cleaning", "laundry service", "garment bag"),
            ("miscellaneous fee", "service charge", "administrative cost"),
            ("pet food", "pet accessories", "litter"),
            ("unclassified purchase", "service payment", "generic item"),
            ("courier service", "envelope", "address label"),
            ("membership fee", "renewal charge", "service document"),
        ],
        "contexts": ["miscellaneous purchase", "general service", "uncategorized expense", "other payment"],
    },
}


def _clean_merchant(merchant: str, rng: random.Random) -> str:
    # Merchant strings stay realistic but are never the sole evidence. Light
    # OCR-style noise is applied to some originals to improve robustness.
    variants = {
        "URBAN STYLE": ["URBAN STYLE", "URBAN STYLEE", "URBAN STYIE"],
        "Domino's Pizza": ["Domino's Pizza", "Dominos Pizza", "D0min0's P1zza"],
        "Harbor Hotel": ["Harbor Hotel", "Harbour Hotel", "Harbor Hotl"],
    }
    choices = variants.get(merchant, [merchant])
    return rng.choice(choices)


def _build_originals() -> tuple[Example, ...]:
    rng = random.Random(RANDOM_SEED)
    examples: list[Example] = []
    for category in CATEGORIES:
        seed = _CATEGORY_SEEDS[category]
        item_sets = seed["item_sets"]
        for merchant_index, merchant in enumerate(seed["merchants"]):
            # Two bundles per merchant keep the corpus balanced without making the
            # merchant name a shortcut for the label.
            item_indices = (
                merchant_index % len(item_sets),
                (merchant_index + len(item_sets) // 2) % len(item_sets),
            )
            for item_index in item_indices:
                items = item_sets[item_index]
                selected_items = items if item_index % 2 == 0 else (items[1], items[2], items[0])
                context = seed["contexts"][(merchant_index + item_index) % len(seed["contexts"])]
                for variant in range(2):
                    noisy_merchant = _clean_merchant(merchant, rng) if variant else merchant
                    shuffled_items = list(selected_items)
                    if variant:
                        rng.shuffle(shuffled_items)
                    text = (
                        f"Merchant: {noisy_merchant}. Context: {context}. "
                        f"Items: {', '.join(shuffled_items)}. Total paid."
                    )
                    group = hashlib.sha256(
                        f"{ORIGINAL_VERSION}|{category}|{merchant_index}|{item_index}".encode()
                    ).hexdigest()[:12]
                    examples.append(
                        Example(
                            text=text,
                            category=category,
                            group=group,
                            merchant=noisy_merchant,
                            items=tuple(shuffled_items),
                        )
                    )
    return tuple(examples)


ORIGINAL_EXAMPLES: tuple[Example, ...] = _build_originals()

DATASET_FINGERPRINT = hashlib.sha256(
    "\n".join(
        f"{example.category}|{example.group}|{example.text}"
        for example in sorted(
            ORIGINAL_EXAMPLES,
            key=lambda item: (item.category, item.group, item.text),
        )
    ).encode("utf-8")
).hexdigest()


def _augment(example: Example, rng: random.Random) -> Example:
    """Create one OCR-style variant; it always inherits the original's group."""
    noisy_items = []
    for item in example.items:
        if rng.random() < 0.18:
            noisy_items.append(item.upper())
        elif rng.random() < 0.18:
            noisy_items.append(item.replace(" ", ""))
        else:
            noisy_items.append(item)
    shuffled = list(noisy_items)
    rng.shuffle(shuffled)
    prefix = rng.choice(["Receipt", "Invoice", "Bill", "Purchase"])
    return Example(
        text=(
            f"{prefix}. Merchant: {example.merchant}. "
            f"Items: {', '.join(shuffled)}. Total paid."
        ),
        category=example.category,
        group=example.group,
        merchant=example.merchant,
        items=tuple(shuffled),
        augmented=True,
    )


def original_examples() -> tuple[Example, ...]:
    return ORIGINAL_EXAMPLES


def augmented_examples(seed: int = RANDOM_SEED) -> tuple[Example, ...]:
    rng = random.Random(seed)
    return tuple(_augment(example, rng) for example in ORIGINAL_EXAMPLES)


def build_dataset(
    include_augmented: bool = True,
    seed: int = RANDOM_SEED,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> DatasetSplit:
    """Split originals by group first, then attach augmentations to their group.

    The untouched test partition is never used by model selection or training.
    """
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must leave a test partition.")

    by_group: dict[str, list[Example]] = defaultdict(list)
    for example in ORIGINAL_EXAMPLES:
        by_group[example.group].append(example)
    group_labels = {
        group: Counter(example.category for example in examples).most_common(1)[0][0]
        for group, examples in by_group.items()
    }
    rng = random.Random(seed)
    groups = list(by_group)
    rng.shuffle(groups)
    # Stratify groups by their dominant label while retaining deterministic order.
    by_label: dict[str, list[str]] = defaultdict(list)
    for group in groups:
        by_label[group_labels[group]].append(group)

    train_groups: set[str] = set()
    validation_groups: set[str] = set()
    test_groups: set[str] = set()
    for label in sorted(by_label):
        label_groups = by_label[label]
        n_train = max(1, round(len(label_groups) * train_fraction))
        n_validation = max(1, round(len(label_groups) * validation_fraction))
        n_validation = min(n_validation, len(label_groups) - n_train - 1)
        train_groups.update(label_groups[:n_train])
        validation_groups.update(label_groups[n_train:n_train + n_validation])
        test_groups.update(label_groups[n_train + n_validation:])

    def collect(selected_groups: Iterable[str], augmented: bool) -> tuple[Example, ...]:
        selected: list[Example] = []
        for group in sorted(selected_groups):
            selected.extend(by_group[group])
            if augmented and include_augmented:
                for example in by_group[group]:
                    selected.append(_augment(example, random.Random(f"{seed}|{group}|{example.text}")))
        return tuple(selected)

    def ordered(examples: tuple[Example, ...]) -> tuple[Example, ...]:
        return tuple(sorted(examples, key=lambda e: (e.category, e.group, e.text, e.augmented)))

    return DatasetSplit(
        train=ordered(collect(train_groups, True)),
        validation=ordered(collect(validation_groups, True)),
        test=collect(test_groups, False),  # untouched: originals, no augmentation
    )


def audit_dataset() -> dict[str, Any]:
    """Return deterministic audit facts for documentation and tests."""
    originals = original_examples()
    augmented = augmented_examples()
    split = build_dataset()
    combined = originals + augmented
    texts = [example.text for example in originals]
    groups = defaultdict(set)
    labels_by_group: dict[str, set[str]] = defaultdict(set)
    for example in originals:
        groups[example.group].add(example)
        labels_by_group[example.group].add(example.category)

    all_groups = {
        "train": {example.group for example in split.train},
        "validation": {example.group for example in split.validation},
        "test": {example.group for example in split.test},
    }
    text_counts = Counter(texts)
    merchants = {example.merchant.lower() for example in originals}
    return {
        "version": ORIGINAL_VERSION,
        "fingerprint": DATASET_FINGERPRINT,
        "seed": RANDOM_SEED,
        "original_count": len(originals),
        "augmented_count": len(augmented),
        "combined_count": len(combined),
        "unique_text_count": len(set(texts)),
        "duplicate_text_count": sum(count - 1 for count in text_counts.values() if count > 1),
        "near_duplicate_groups": sum(1 for items in groups.values() if len(items) > 1),
        "synthetic_count": len(combined),
        "real_customer_count": 0,
        "merchant_count": len(merchants),
        "ambiguous_group_labels": sum(1 for labels in labels_by_group.values() if len(labels) > 1),
        "missing_text_count": sum(1 for example in originals if not example.text.strip()),
        "category_distribution": dict(sorted(Counter(example.category for example in originals).items())),
        "split_counts": {
            "train": len(split.train),
            "validation": len(split.validation),
            "test": len(split.test),
        },
        "split_group_counts": {name: len(value) for name, value in all_groups.items()},
        "split_group_overlap": {
            "train_validation": len(all_groups["train"] & all_groups["validation"]),
            "train_test": len(all_groups["train"] & all_groups["test"]),
            "validation_test": len(all_groups["validation"] & all_groups["test"]),
        },
    }
