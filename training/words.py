"""
The wake words the training scripts know: what to synthesize for each and where its data lives.

Every script takes --word <name>. Shared by all words (in data/): the Piper voices, the room noise, the ACAV
negatives and the validation set. Per word: synthesized clips, features, and the folder of the user's own recordings
(<recordings>/*.mp3 — TTS clips made by hand, <recordings>/pi-rec/*.wav — live recordings from the speaker).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(HERE, "data")

# ordinary speech by the same voices, so that "a synthetic voice" doesn't become a cue for the phrase
SPEECH = [
    "включи музыку погромче", "какая завтра погода", "поставь будильник на семь утра",
    "слушай, а ты сегодня что делаешь вечером", "я не знаю, давай потом решим",
    "выключи свет в комнате", "пойдём пить чай", "это очень интересная идея",
]

WORDS = {
    "hey_peedor": dict(
        wake=["хэй пидор", "хей пидор", "эй пидор"],  # the phrase as a transcript may spell it
        data=DATA,  # the first word: its clips and features sit in data/ itself
        recordings=os.path.join(ROOT, "hey-peedor"),
        piper_pos=["хэй пидор", "хэй, пидор", "хэй пидор!", "хэй, пидор!"],
        piper_neg=[
            # similar sounding / parts of the phrase
            "хэй", "пидор", "пидор хэй", "хэй пират", "хэй повар", "хэй пилот", "хэй пинок", "хэй пикап",
            "хэй педаль", "хэй подарок", "хэй погода", "хэй привет", "эй подожди", "эй водитель", "эй бидон",
            "пидорас", "хэй кто там", "хэй вы", "эй, Пётр", "хэй, диор", "окей гугл", "эй сири",
            # ordinary speech
            "включи музыку", "сделай погромче", "какая сегодня погода", "привет, как дела",
            "я иду домой", "выключи свет", "поставь таймер на пять минут", "что нового",
        ],
        xai_pos=[  # (tag, text)
            ("plain", "хэй пидор"),
            ("excl", "Хэй, пидор!"),
            ("quest", "Хей, пидор?"),
            ("loud", "<loud>Хэй, пидор!</loud>"),
            ("fast", "<fast>хэй пидор</fast>"),
        ],
        xai_neg=[
            "хэй", "пидор", "пидорас", "хэй пират", "хэй повар", "хэй пилот", "хэй подарок", "хэй привет",
            "эй подожди", "хэй, дорогой", "пидор хэй", "окей гугл",
        ] + SPEECH,
    ),
    "alo_iris": dict(
        wake=["алё ирис", "алло ирис", "ало ирис"],
        data=os.path.join(DATA, "alo_iris"),
        recordings=os.path.join(ROOT, "recordings", "alo-iris"),
        # «алло» with a hard «л» is the same call to the speaker, so it is a positive too
        piper_pos=["алё ирис", "алё, ирис", "алё ирис!", "алё, ирис!", "алло, ирис"],
        piper_neg=[
            # the parts of the phrase and the phrase the other way round
            "алё", "алло", "ирис", "ирис алё",
            # a phone call next to the speaker: «алё» followed by a name or a greeting
            "алё, Ириш", "алё, Ира", "алё, Ирин", "алё, Борис", "алё, Денис", "алё, Крис", "алё, Лариса",
            "алё, привет", "алё, да, слушаю", "алё, это кто", "алё, ты где", "алё, мам", "алло, добрый день",
            # the name after another call word: only «алё» wakes this speaker
            "хэй, Ирис", "окей, Ирис", "слушай, Ирис", "эй, Ириш",
            # the other speakers and assistants at home
            "хэй, Керикс", "окей, Керикс", "эй, Сири", "окей, гугл", "алё, Алиса",
            # the same sounds in ordinary speech
            "купи ирис", "курица и рис", "алые ирисы", "а лёд и рис", "Алёна и Борис", "налей и рис",
            "какой сюрприз", "это каприз", "ириски",
        ] + SPEECH,
        xai_pos=[
            ("plain", "алё ирис"),
            ("excl", "Алё, Ирис!"),
            ("quest", "Алё, Ирис?"),
            ("loud", "<loud>Алё, Ирис!</loud>"),
            ("fast", "<fast>алё ирис</fast>"),
            ("allo", "Алло, Ирис!"),
        ],
        xai_neg=None,  # the same list as for Piper
    ),
}


class Word:
    """Paths and phrase lists of one wake word."""

    def __init__(self, name):
        if name not in WORDS:
            raise SystemExit(f"unknown wake word {name!r}; known: {', '.join(WORDS)}")
        w = WORDS[name]
        self.name = name
        self.wake = w["wake"]  # in a speech corpus these are the phrase itself, not a false activation
        self.data = w["data"]
        self.tts = os.path.join(self.data, "tts")  # Piper + macOS say
        self.xai = os.path.join(self.data, "xai")
        self.features = os.path.join(self.data, "features")
        self.recordings = w["recordings"]
        self.piper_pos, self.piper_neg = w["piper_pos"], w["piper_neg"]
        self.xai_pos = w["xai_pos"]
        self.xai_neg = w["xai_neg"] or w["piper_neg"]


def add_argument(parser):
    parser.add_argument("--word", default="hey_peedor", choices=sorted(WORDS), help="the wake word to work on")
