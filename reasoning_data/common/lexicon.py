"""Per-language vocabulary for the synthetic comparative-reasoning dataset.

Each language supplies its own entity name pool, attribute nouns (height, age,
price, quantity), comparison/relation words, and sentence templates -- nothing
is shared or translated between Hindi and Nepali, per the assignment's
independence requirement (separate finetuning corpora, no shared data).

A `Lexicon` is a plain data container, not logic -- `reasoning_data/common/
generate.py` is the templating engine that consumes one of these to produce
actual examples. Keeping the two separate means the *same* generation logic
(entity sampling, chain construction, leakage-safe splitting) runs for both
languages, while every user-facing string is genuinely native-language text,
not a translated English template with names swapped in.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Lexicon:
    """Native-language vocabulary and templates for one language's dataset.

    Attributes:
        language: Language name, matches the pretraining config's `language`.
        entities: Pool of person/item names in the language's own script.
            Split into train/val/test disjoint subsets by the caller -- this
            pool is just the full set to split from.
        attributes: Maps an attribute key ("height", "age", "price",
            "quantity") to (noun phrase, unit label) in-language, used to
            render "X is N <unit> tall" style clauses.
        comparative: Maps attribute key to (comparative adjective for
            "greater", comparative adjective for "smaller") -- e.g. Hindi
            height uses "लंबा"/"छोटा" (taller/shorter) while price uses
            "महँगा"/"सस्ता" (costlier/cheaper), since a natural comparison
            does not reuse one generic greater/smaller pair across
            attributes in real usage.
        relation_words: (greater_word, smaller_word, equal_word) used as the
            answer text for pairwise/chained "what is the relation" questions
            -- distinct from the attribute-specific comparative adjectives,
            since a multi-hop chain question ("what is the relation between
            A and C") asks for an abstract relation, not "who is taller".
        templates: Named sentence templates (see `reasoning_data/common/
            generate.py` for the exact keys expected and their `{}` slots).
    """

    language: str
    entities: tuple[str, ...]
    attributes: dict[str, tuple[str, str]]
    comparative: dict[str, tuple[str, str]]
    relation_words: tuple[str, str, str]
    templates: dict[str, str]


HINDI = Lexicon(
    language="hindi",
    # 40 common Hindi given names -- enough that a 60/20/20 entity-level
    # split (see split_entities in generate.py) leaves each split with a
    # comfortably large, non-overlapping pool.
    entities=(
        "राम", "श्याम", "हरि", "गीता", "सीता", "मोहन", "सोहन", "रवि",
        "सुनीता", "कमला", "विजय", "अजय", "प्रिया", "नेहा", "अमित", "सुमित",
        "राजू", "काजल", "दीपक", "अंजलि", "विकास", "पूजा", "संजय", "रेखा",
        "अनिल", "सुनील", "मीना", "कविता", "राकेश", "मुकेश", "सरिता", "ललिता",
        "गोपाल", "शिवम", "आरती", "निशा", "प्रकाश", "उमा", "बलराम", "यशोदा",
        "मनोज", "सुरेश", "रमेश", "दिनेश", "महेश", "गणेश", "जितेंद्र", "नरेंद्र",
        "सुरेंद्र", "योगेश", "किरण", "पवन", "नितिन", "मनीषा", "सपना", "शिल्पा",
        "स्वाति", "वंदना", "रश्मि", "ममता", "गौरव", "सौरभ", "अभिषेक", "रोहित",
        "वरुण", "तरुण", "हेमंत", "विनोद", "प्रदीप", "संदीप", "अरुण", "तरुणा",
    ),
    attributes={
        "height": ("लंबाई", "सेंटीमीटर"),
        "age": ("उम्र", "साल"),
        "price": ("कीमत", "रुपये"),
        "quantity": ("मात्रा", "किलो"),
    },
    comparative={
        "height": ("लंबा", "छोटा"),
        "age": ("बड़ा", "छोटा"),
        "price": ("महँगा", "सस्ता"),
        "quantity": ("ज़्यादा", "कम"),
    },
    relation_words=("अधिक", "कम", "बराबर"),
    templates={
        # Transitive ordering: "A > B, B > C. Who is <smallest/largest>?"
        "transitive_order": (
            "{a} {comp_gt} है {b} से। {b} {comp_gt} है {c} से। "
            "सबसे {sup} कौन है?"
        ),
        # Pairwise attribute comparison with explicit numeric values.
        "pairwise_attr": (
            "{a} की {attr_noun} {val_a} {unit} है। "
            "{b} की {attr_noun} {val_b} {unit} है। "
            "क्या {a} की {attr_noun} {b} से ज़्यादा है, कम है, या बराबर है?"
        ),
        # Three-entity attribute comparison, "who is the most/least <attr>".
        "three_way_attr": (
            "{a} की {attr_noun} {val_a} {unit} है। "
            "{b} की {attr_noun} {val_b} {unit} है। "
            "{c} की {attr_noun} {val_c} {unit} है। "
            "सबसे {sup} {attr_noun} किसकी है?"
        ),
        # Multi-hop chained relation: A>B, B>C => relation between A and C.
        # comp1/comp2 are filled independently (not both from the same
        # comparative direction) so the answer is not readable off either
        # premise alone -- see make_chained_relation's docstring.
        "chained_relation": (
            "{a} {comp1} है {b} से। {b} {comp2} है {c} से। "
            "{a} और {c} के बीच क्या संबंध है -- {a} {c} से अधिक है, कम है, "
            "या बराबर है?"
        ),
    },
)

NEPALI = Lexicon(
    language="nepali",
    entities=(
        "राम", "श्याम", "हरि", "गीता", "सीता", "मोहन", "सोहन", "रवि",
        "सुनिता", "कमला", "विजय", "अजय", "प्रिया", "नेहा", "अमित", "सुमित",
        "राजु", "काजल", "दीपक", "अञ्जली", "विकास", "पूजा", "संजय", "रेखा",
        "अनिल", "सुनिल", "मीना", "कविता", "राकेश", "मुकेश", "सरिता", "ललिता",
        "गोपाल", "शिवम", "आरती", "निशा", "प्रकाश", "उमा", "वीरेन्द्र", "यशोदा",
        "मनोज", "सुरेश", "रमेश", "दिनेश", "महेश", "गणेश", "जितेन्द्र", "नरेन्द्र",
        "सुरेन्द्र", "योगेश", "किरण", "पवन", "नितिन", "मनिषा", "सपना", "शिल्पा",
        "स्वाति", "वन्दना", "रश्मि", "ममता", "गौरव", "सौरभ", "अभिषेक", "रोहित",
        "वरुण", "तरुण", "हेमन्त", "विनोद", "प्रदीप", "सन्दीप", "अरुण", "तारा",
    ),
    attributes={
        "height": ("उचाइ", "सेन्टिमिटर"),
        "age": ("उमेर", "वर्ष"),
        "price": ("मूल्य", "रुपैयाँ"),
        "quantity": ("परिमाण", "किलो"),
    },
    comparative={
        "height": ("अग्लो", "होचो"),
        "age": ("जेठो", "कान्छो"),
        "price": ("महँगो", "सस्तो"),
        "quantity": ("बढी", "कम"),
    },
    relation_words=("बढी", "कम", "बराबर"),
    templates={
        "transitive_order": (
            "{a} {b} भन्दा {comp_gt} छ। {b} {c} भन्दा {comp_gt} छ। "
            "सबैभन्दा {sup} को हो?"
        ),
        "pairwise_attr": (
            "{a} को {attr_noun} {val_a} {unit} छ। "
            "{b} को {attr_noun} {val_b} {unit} छ। "
            "के {a} को {attr_noun} {b} भन्दा बढी छ, कम छ, या बराबर छ?"
        ),
        "three_way_attr": (
            "{a} को {attr_noun} {val_a} {unit} छ। "
            "{b} को {attr_noun} {val_b} {unit} छ। "
            "{c} को {attr_noun} {val_c} {unit} छ। "
            "सबैभन्दा {sup} {attr_noun} कसको छ?"
        ),
        "chained_relation": (
            "{a} {b} भन्दा {comp1} छ। {b} {c} भन्दा {comp2} छ। "
            "{a} र {c} बीच के सम्बन्ध छ -- {a} {c} भन्दा बढी छ, कम छ, "
            "या बराबर छ?"
        ),
    },
)

LEXICONS: dict[str, Lexicon] = {"hindi": HINDI, "nepali": NEPALI}
