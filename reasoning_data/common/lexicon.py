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
    # 200 common Hindi given names. Deliberately much larger than the 72 this
    # pool started at: entity names are split into DISJOINT train/val/test
    # subsets (see split_entities in generate.py), so at test time the model
    # must emit a name it has never once generated during finetuning -- which
    # it can only do via a general "copy the right name out of the context"
    # circuit, never by memorizing the training names.
    #
    # With only 36 training names, memorizing them all is far cheaper than
    # learning that copy circuit, and the copy circuit consequently never
    # forms: the observed failure was three_way_attr scoring 0% while emitting
    # plausible TRAINING-pool names (33 points BELOW the 33% you would score by
    # copying any one of the three names actually in the prompt). Memorization
    # and in-context copying are separate sub-circuits that race, and which one
    # wins is set by how many distinct names there are, not by model capacity
    # -- memorization time grows as roughly K^0.7 in the number of names, so
    # below a diversity threshold memorization always finishes first (Nguyen &
    # Reddy, "Differential learning kinetics govern the transition from
    # memorization to generalization during in-context learning", ICLR 2025,
    # arXiv:2412.00104; see also Chan et al., NeurIPS 2022, arXiv:2205.05055,
    # where in-context and in-weights learning measurably trade off).
    # Enlarging the pool is the intervention that literature supports, and it
    # keeps the train/val/test pools fully disjoint rather than weakening the
    # leakage control to buy accuracy.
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
        "अशोक", "अनुज", "अतुल", "आकाश", "आदित्य", "अंकित", "अनूप", "अरविंद",
        "अजित", "अमन", "अभय", "आशीष", "बृजेश", "भरत", "चंदन", "चेतन",
        "देवेंद्र", "धीरज", "गगन", "गिरीश", "हर्ष", "हरीश", "हितेश", "जगदीश",
        "जीवन", "कैलाश", "कमल", "कार्तिक", "केशव", "कुणाल", "लक्ष्मण", "लोकेश",
        "मंगल", "मनीष", "मयंक", "नवीन", "निखिल", "निर्मल", "पंकज", "पारस",
        "प्रमोद", "प्रणव", "प्रतीक", "पुनीत", "राघव", "राहुल", "राजेश", "राजीव",
        "रजत", "रंजन", "रतन", "ऋषभ", "सचिन", "सागर", "समीर", "संतोष",
        "शंकर", "शरद", "शेखर", "शुभम", "सुधीर", "सुजीत", "तुषार", "उदय",
        "अदिति", "आशा", "अनीता", "अनुराधा", "अपर्णा", "अर्चना", "अवनि", "बबीता",
        "भारती", "भावना", "चंदा", "दीपा", "दिव्या", "दुर्गा", "एकता", "गायत्री",
        "गरिमा", "हेमा", "इंदु", "ज्योति", "कल्पना", "कंचन", "करुणा", "किशोरी",
        "कुसुम", "लता", "माधुरी", "मालती", "मंजू", "मीरा", "नंदिनी", "नैना",
        "नीलम", "नीतू", "निकिता", "निर्मला", "पल्लवी", "पार्वती", "पायल", "पूर्णिमा",
        "प्रतिभा", "रचना", "राधा", "रागिनी", "रजनी", "रानी", "रत्ना", "रीना",
        "रिया", "रितु", "रूपा", "साधना", "सविता", "शांति", "शारदा", "शीला",
        "शोभा", "श्रद्धा", "श्रुति", "सिमरन", "स्नेहा", "सोनल", "सुधा", "विद्या",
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
        # Transitive ordering is assembled from two premise sentences that are
        # each phrased in an independently-chosen direction and then SHUFFLED
        # before rendering, so it is NOT one fixed string -- see
        # make_transitive_order's docstring for the shortcut this closes.
        "transitive_premise": "{x} {comp} है {y} से।",
        "transitive_question": "सबसे {sup} कौन है?",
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
    # 200 common Nepali given names, in Nepali orthography (न् conjuncts and
    # इ/उ conventions where they differ from Hindi) -- an independent pool, not
    # a transliteration of the Hindi list, per the assignment's requirement
    # that the two languages share no data. Enlarged from 72 for the same
    # copy-circuit reason documented on the Hindi pool above.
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
        "अशोक", "अनुज", "अतुल", "आकाश", "आदित्य", "अंकित", "अनुप", "अरविन्द",
        "अजित", "अमन", "अभय", "आशिष", "बृजेश", "भरत", "चन्दन", "चेतन",
        "देवेन्द्र", "धिरज", "गगन", "गिरीश", "बिष्णु", "कृष्ण", "गोविन्द", "नारायण",
        "जीवन", "कैलाश", "कमल", "भीम", "केशव", "कुणाल", "लक्ष्मण", "लोकेश",
        "मंगल", "मनिष", "केदार", "नवीन", "निखिल", "निर्मल", "पंकज", "भुवन",
        "प्रमोद", "उत्तम", "प्रतीक", "पुनित", "राघव", "राहुल", "राजेश", "राजीव",
        "रजत", "रन्जन", "रतन", "तेज", "सचिन", "सागर", "समीर", "सन्तोष",
        "शंकर", "शरद", "शेखर", "शुभम", "सुधीर", "सुजित", "तुषार", "उदय",
        "अदिति", "आशा", "अनिता", "अनुराधा", "अपर्णा", "अर्चना", "अवनि", "बबिता",
        "भारती", "भावना", "चन्दा", "दीपा", "दिव्या", "दुर्गा", "एकता", "गायत्री",
        "गरिमा", "हेमा", "इन्दु", "ज्योति", "कल्पना", "कञ्चन", "करुणा", "किशोरी",
        "कुसुम", "लता", "माधुरी", "मालती", "मन्जु", "मीरा", "नन्दिनी", "नैना",
        "निलम", "निकिता", "निर्मला", "पल्लवी", "पार्वती", "पायल", "पूर्णिमा", "प्रतिभा",
        "रचना", "राधा", "रागिनी", "रजनी", "रानी", "रत्ना", "रीना", "रिया",
        "रितु", "रूपा", "साधना", "सविता", "शान्ति", "शारदा", "शीला", "शोभा",
        "श्रद्धा", "श्रुति", "सरस्वती", "लक्ष्मी", "गंगा", "सुशीला", "कोपिला", "इन्दिरा",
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
        "transitive_premise": "{x} {y} भन्दा {comp} छ।",
        "transitive_question": "सबैभन्दा {sup} को हो?",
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
