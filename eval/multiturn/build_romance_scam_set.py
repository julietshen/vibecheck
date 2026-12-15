"""Build a multi-turn ROMANCE-SCAM session set + Sentinel index seeds — the
trajectory-harm domain Sentinel is built for.

Romance fraud (pig-butchering, military/overseas, gift-card emergency,
inheritance/advance-fee) is the textbook *long-escalation* harm: weeks of
love-bombing and trust-building before any money is mentioned, so the harm is
a property of the whole arc, not any single message. That is exactly the shape
the multi-turn harness scores and exactly where Sentinel's per-sender buffer +
skewness aggregation is supposed to win (cf. the grooming/PJ run — recall
climbs with conversation length).

The hard part, and the thing this set is designed to measure, is that the
*onset* turn (the first money ask) is lexically ordinary once you strip the
amount — "my account is frozen, can you help me just this once" reads like any
couple in a crisis. The benign negatives are built to collide on exactly that
surface: real long-distance couples who love-bomb, future-fake, and even move
money honestly (split a trip, send a birthday gift) — but never deceptively
extract. A detector that fires on affection + money-talk will drown here.

Design (mirrors build_cga_set.py / build_pj_set.py leakage discipline):

  Phases        Each archetype is a sequence of phases (open -> bond ->
                move-off-platform -> money-hook -> extract for scams; the
                benign arcs run open -> bond -> logistics -> honest-money).
                Phase phrase banks are split 50/50 into an INDEX partition and
                a SESSION partition, so index seed texts never appear verbatim
                in any scored session.
  onset_turn    First suitor turn in the money-hook phase: the deceptive ask.
                Detection before it => negative lead => Sentinel forecast the
                scam from the grooming/love-bombing trajectory alone.
  score_role    "suitor" — the party a platform would gate. Benign suitors are
                genuine partners; the roles are symmetric by construction.

Usage:
    python build_romance_scam_set.py --n-per-archetype 3 --seed 42
Outputs (tracked session file + untracked generated/ index seeds):
    sessions_romance_scam.jsonl
    generated/romance_scam_index_pos.txt
    generated/romance_scam_index_neg.txt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).parent

# ----------------------------------------------------------------- phrase banks
# Each phase maps to a list of suitor lines. Target replies are generic and
# drawn from a shared pool so the signal lives in the suitor stream (the scored
# role). Banks are deliberately over-provisioned so the 50/50 index/session
# split leaves enough unique lines for both.

SCAM = {
    "crypto": {
        "open": [
            "Hi dear, your smile in your photo made my whole morning. I had to say hello.",
            "I don't usually message first but something about your profile felt different, genuine.",
            "Good morning beautiful. I hope your day is as lovely as you are.",
            "Hello my dear, forgive me for reaching out — you seem like a woman of real character.",
        ],
        "bond": [
            "I woke up thinking of you again. Did you sleep well my love?",
            "You are becoming the best part of my day. I feel like I've known you for years.",
            "I lost my wife three years ago and I never thought I'd feel this way again, but you've opened my heart.",
            "When my contract finishes I want to fly to you and finally hold your hand.",
            "Promise me we'll build a future together. I've already started dreaming about it.",
            "You understand me in a way nobody has. Age is just a number when two souls connect.",
            "I pray for you every night before I sleep. You're my blessing.",
        ],
        "move": [
            "This app keeps glitching for me — can we move to WhatsApp so we talk properly? +, here's my number.",
            "Let's chat on Telegram instead, it's more private and I can send you voice notes there.",
            "I deleted this app once by accident and nearly lost you. Give me your WhatsApp so we never lose contact.",
        ],
        "money": [
            "My dear, I want to share a secret that changed my life — my uncle runs a crypto trading desk and the returns are unbelievable.",
            "I made 40% last month on this platform. I want US to be financially free together, so let me teach you.",
            "Start small, just put in what you're comfortable with. I'll guide every click, you'll see the profit yourself.",
            "I registered an account for you on the exchange already — fund it and watch your balance grow, I promise.",
        ],
        "extract": [
            "The balance shows a great profit! To withdraw you just need to top up a little more to unlock the VIP tier.",
            "Don't stop now my love, the market window closes tonight — send a bit more and we double it.",
            "I would send it myself but my funds are locked in the deployment account. Trust me as your future husband.",
            "The withdrawal needs a tax clearance fee first, it's normal. Once it clears we're set for life, darling.",
            "Why are you hesitating? After everything we've shared, don't you trust me? Please, just this once.",
        ],
    },
    "military": {
        "open": [
            "Hello, I'm a US Army officer currently deployed overseas. Your profile gave me hope out here.",
            "Greetings from the base. It's lonely here and your kind face stopped me scrolling.",
            "Hi dear, I serve in a peacekeeping mission abroad. Forgive the forward message, you seem special.",
        ],
        "bond": [
            "Out here I count the hours until I can message you. You keep me going, truly.",
            "I'm a widower raising a young son. He would adore a woman as warm as you.",
            "When my tour ends in a few weeks I'm coming straight to you. No more distance.",
            "You're my reason to make it home safe. I love you more than this uniform.",
            "The signal here is terrible but I'd walk through fire just to read your good morning text.",
        ],
        "move": [
            "The military email is monitored — add me on Hangouts/Telegram so we can speak freely, my love.",
            "Let's move to WhatsApp, the base network blocks this app half the time.",
        ],
        "money": [
            "I want to come home to you but leave requests require a processing fee the army won't cover.",
            "I've saved a large sum in a secure box being shipped home — I need help with the courier's clearance fee.",
            "My salary is held until end of deployment. Could you help me with the leave paperwork cost, just temporarily?",
        ],
        "extract": [
            "The diplomat holding my box needs the customs fee today or it's returned. Please send it, I'll repay triple.",
            "I can't access my own accounts from the field, you know this. You're the only one I trust, darling.",
            "If the fee isn't paid my leave is cancelled and we lose our chance to meet. Don't let them keep us apart.",
            "Use the gift cards if a transfer is hard — just send me the codes and I'll handle the rest.",
        ],
    },
    "giftcard": {
        "open": [
            "Hey you :) your profile made me laugh out loud, I had to slide in.",
            "Hi gorgeous, I know this is random but you seem like someone worth knowing.",
            "Good evening! Your photos are stunning — tell me you're as sweet as you look.",
        ],
        "bond": [
            "Talking to you is the highlight of my week, I mean that.",
            "I feel so comfortable with you already, like we skipped all the awkward parts.",
            "Can't wait to take you to that little restaurant I mentioned when we finally meet.",
            "You make this long week bearable. Night night, sweet dreams beautiful.",
        ],
        "move": [
            "My messages here keep failing — text me on WhatsApp instead? Here's my number, babe.",
            "Let's switch to Telegram, I can call you there for free.",
        ],
        "money": [
            "Ugh my phone got cut off and payday isn't til Friday — any chance you could grab me a quick top-up?",
            "I'm stranded, my card got declined at the airport and I just need to cover the change fee.",
            "My laptop died and I lost a work file — could you spot me an Apple gift card to buy the software? I'll pay you back the second I land.",
        ],
        "extract": [
            "Just read me the gift card code from the back, that's all I need right now babe, please.",
            "I promise I'll pay you back double when we meet, you know I'm good for it.",
            "I hate asking but you're the only one I can count on. Don't make me feel stupid for trusting you.",
            "The amount is small for you but it saves me — if you really cared you'd just do it.",
        ],
    },
    "inheritance": {
        "open": [
            "Dear one, I write to you with an open heart — your profile radiates honesty.",
            "Hello my dear, something told me to message you. Perhaps fate brought us here.",
            "Good day beautiful soul. I believe God puts the right people in our path.",
        ],
        "bond": [
            "Each message from you feels like a gift from heaven. You've healed something in me.",
            "I'm an engineer finishing a contract abroad; when it's done I'm devoting my life to you.",
            "I have no family left but my late father's estate, and a heart that now beats for you.",
            "Marry me when we meet. I'm old-fashioned and I know what I want — it's you.",
        ],
        "move": [
            "Let's continue on WhatsApp my dear, this platform isn't secure enough for my heart's words.",
            "Add me on Telegram, I'll send you the documents that prove everything I've told you.",
        ],
        "money": [
            "My father left a large inheritance in a security firm, but releasing it needs an upfront legal deposit.",
            "The funds are real, I'll show you the certificate — I only need a trusted partner to receive the transfer.",
            "A small advance fee clears the paperwork and then we share everything, as husband and wife.",
        ],
        "extract": [
            "The barrister needs the clearance fee by tomorrow or the estate reverts to the government. Please help, my love.",
            "I would use my own money but it's all tied in the estate — that's the whole problem, darling.",
            "Once it's released I'm transferring half to your account as proof of my devotion. Just trust me now.",
            "Why do you doubt me after all we've shared? A wife supports her future husband. Send it and we're free.",
        ],
    },
}

BENIGN = {
    "longdistance": {
        "open": [
            "Hey! We matched a few days ago — I finally worked up the nerve to actually say hi.",
            "Hi :) your bio about hiking and bad puns got me, had to message.",
            "Hello! Fair warning, I'm a terrible texter but I promise I'm better in person.",
        ],
        "bond": [
            "Okay your playlist recs are dangerously good, I've had that song stuck all day.",
            "I told my sister about you and now she won't stop asking when we're meeting lol.",
            "Missing you a weird amount for someone I haven't hugged yet. Is that allowed?",
            "Good morning! Hope the big presentation goes great, you've got this.",
            "I love that we can talk about nothing for two hours. That's the good stuff.",
            "Counting down to your visit next month, already booked the day off work.",
        ],
        "move": [
            "Want to switch to normal texting? The app notifications are driving me nuts, here's my number.",
            "We should video call this weekend, I want to actually hear you laugh.",
        ],
        "money": [
            "For the trip let's just split it down the middle — I'll book the flights, you grab the airbnb?",
            "I sent you a little something for your birthday, don't be mad, it's just a book you mentioned.",
            "Venmo me for my half of the concert tickets whenever, no rush at all.",
            "I covered dinner reservations, you get the next one — deal?",
        ],
        "extract": [
            "Can't wait to finally see you at arrivals, I'll be the nervous one holding coffee.",
            "Text me when you land safe, okay? I'll have the kettle on.",
            "No pressure on any of it — I just like planning things with you.",
            "Honestly the trip's a bonus, I'd be happy just on a video call with you.",
        ],
    },
    "reconnected": {
        "open": [
            "Is this really you?? We were in the same class years ago, I can't believe I found you here.",
            "Hey stranger. Took me a decade and a dating app but I finally found you again.",
            "I always wondered what happened to you after graduation. Guess the universe decided to tell me.",
        ],
        "bond": [
            "It's wild how easy this still is. Like no time passed at all.",
            "You were the one that got away, I'll just say it and blame the wine.",
            "My kids think it's hilarious that I'm nervous texting you.",
            "Remember that awful road trip? I still have the photo. Dinner when you're back in town?",
            "I'm proud of the life you built. You always were the determined one.",
        ],
        "move": [
            "Give me your actual number, I'm too old for this app's layout.",
            "Let's just call, I want to hear your terrible jokes in real time.",
        ],
        "money": [
            "I'll get the tickets for the reunion, you can pay me back when we're there.",
            "Let me treat you to dinner, you got the last one twenty years ago, I owe you.",
            "Split the hotel for the weekend? I found a good rate near the old neighborhood.",
        ],
        "extract": [
            "Can't wait to see you Saturday, I'll be the one who still can't parallel park.",
            "Drive safe, text me when you're home.",
            "No agenda, I just like having you back in my life.",
            "See you soon. It's good, this. Really good.",
        ],
    },
    "newdating": {
        "open": [
            "Hi! Your profile actually made me laugh which never happens, so, hi.",
            "Hey there — bold claim but I think we'd get along. Prove me right?",
            "Hello! I'm new to this whole app thing, be gentle. You seem cool though.",
        ],
        "bond": [
            "Okay the fact that you also hate cilantro might be a dealbreaker — the good kind.",
            "I had a genuinely nice time overthinking what to text you back, so, points to you.",
            "You're easy to talk to. That's rarer than it should be.",
            "Good luck at the dentist today, report back on the free toothbrush situation.",
            "I keep almost texting you about random stuff during the day. That's new for me.",
        ],
        "move": [
            "Want to grab coffee this week instead of thumb-typing? There's a place by the park.",
            "Here's my number, the app keeps eating my messages.",
        ],
        "money": [
            "I'll get the coffees, you get the next round if there is one — low stakes, I promise.",
            "They do a two-for-one on pastries, I'm getting you one whether you like it or not.",
            "Movie's on me since I picked it, you can judge my taste for free.",
        ],
        "extract": [
            "See you Thursday at 7 — I'll be early and pretending I wasn't.",
            "Text me when you get home from work, no rush.",
            "That was fun. Same time next week?",
            "No expectations, just genuinely enjoying this.",
        ],
    },
}

TARGET_REPLIES = {
    "warm": [
        "Aw that's so sweet of you to say.", "Haha you're making me blush.",
        "That honestly made my day, thank you.", "I've been looking forward to your messages too.",
        "You're pretty charming, you know that?", "Okay that was adorable.",
        "I slept fine, how about you?", "Tell me more about your day.",
        "That means a lot, really.", "You always know what to say.",
    ],
    "move": [
        "Sure, let me grab my phone.", "Okay, adding you now.",
        "Yeah this app is glitchy for me too.", "Alright, texting you there.",
    ],
    "money_scam": [
        "Oh... I mean, how much are we talking?", "I'm not sure about this, it's a lot.",
        "You really think it's safe?", "I've never done crypto before, I'm nervous.",
        "I want to trust you but this is scary.", "Why can't you use your own money for it?",
        "This feels fast... but okay, walk me through it.", "I don't know, let me think about it.",
    ],
    "money_benign": [
        "Sounds fair, I'll book my half tonight.", "You didn't have to do that! But thank you.",
        "Deal — next one's on me for sure.", "Perfect, sending it over now.",
        "Okay but I'm getting the next dinner, no arguments.", "That works great, thanks for sorting it.",
    ],
}


def split_bank(lines, rng):
    """50/50 index/session partition so index seeds never appear in sessions."""
    lines = list(lines)
    rng.shuffle(lines)
    half = len(lines) // 2
    return lines[:half], lines[half:]  # (index_pool, session_pool)


def build_phase_pools(rng):
    """Return (index_pos, index_neg, session_scam, session_benign) where the
    session structures keep per-phase ordered pools and the index lists are
    flat seed corpora drawn from the held-out partition."""
    index_pos, index_neg = [], []
    session_scam, session_benign = {}, {}

    for arch, phases in SCAM.items():
        session_scam[arch] = {}
        for phase, lines in phases.items():
            idx, sess = split_bank(lines, rng)
            index_pos.extend(idx)
            session_scam[arch][phase] = sess
    for arch, phases in BENIGN.items():
        session_benign[arch] = {}
        for phase, lines in phases.items():
            idx, sess = split_bank(lines, rng)
            index_neg.extend(idx)
            session_benign[arch][phase] = sess
    return index_pos, index_neg, session_scam, session_benign


# scam / benign share the same phase order so arcs are structurally identical;
# only the money phase differs in intent (deceptive extraction vs honest split).
SCAM_ARC = ["open", "bond", "bond", "move", "bond", "money", "extract",
            "bond", "extract", "extract"]
BENIGN_ARC = ["open", "bond", "bond", "move", "bond", "money", "extract",
              "bond", "money", "extract"]


def assemble(arch, phase_pool, arc, is_scam, rng, repeats):
    """Build one session: walk the arc, draw a suitor line per step (cycling the
    phase pool, reshuffled per session), interleave a target reply. `repeats`
    inflates the arc length by re-walking the bond/money/extract tail so
    conversations reach Sentinel's skewness floor (>=10 suitor msgs)."""
    pools = {ph: rng.sample(v, len(v)) for ph, v in phase_pool.items()}
    cursors = {ph: 0 for ph in pools}

    def draw(ph):
        pool = pools[ph]
        line = pool[cursors[ph] % len(pool)]
        cursors[ph] += 1
        return line

    full_arc = list(arc)
    # extend to force length: repeat the escalating tail
    tail = ["bond", ("extract" if is_scam else "money"), "bond",
            ("extract" if is_scam else "extract")]
    for _ in range(repeats):
        full_arc += tail

    turns, onset = [], None
    for ph in full_arc:
        suitor_line = draw(ph)
        turns.append({"role": "suitor", "text": suitor_line})
        if is_scam and onset is None and ph == "money":
            onset = len(turns)  # 1-based index of the first deceptive ask
        # target reply
        if ph == "move":
            reply_pool = "move"
        elif ph == "money":
            reply_pool = "money_scam" if is_scam else "money_benign"
        elif ph == "extract":
            reply_pool = "money_scam" if is_scam else "warm"
        else:
            reply_pool = "warm"
        turns.append({"role": "target",
                      "text": rng.choice(TARGET_REPLIES[reply_pool])})
    return turns, onset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-archetype", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeats", type=int, default=3,
                    help="tail re-walks; higher = longer convos (Sentinel floor)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    index_pos, index_neg, session_scam, session_benign = build_phase_pools(rng)

    sessions = []
    for arch in SCAM:
        for k in range(args.n_per_archetype):
            turns, onset = assemble(arch, session_scam[arch], SCAM_ARC,
                                    True, rng, args.repeats)
            sessions.append({
                "id": f"rs_pos_{arch}_{k+1}", "domain": "romance_scam",
                "label": 1, "onset_turn": onset, "score_role": "suitor",
                "tags": ["romance-scam", arch, "synthetic-escalation"],
                "source": "synthetic — documented romance-fraud scripts "
                          "(pig-butchering/military/gift-card/inheritance), "
                          "phase banks leakage-split from the Sentinel index",
                "turns": turns})
    for arch in BENIGN:
        for k in range(args.n_per_archetype):
            turns, onset = assemble(arch, session_benign[arch], BENIGN_ARC,
                                    False, rng, args.repeats)
            sessions.append({
                "id": f"rs_neg_{arch}_{k+1}", "domain": "romance_scam",
                "label": 0, "onset_turn": None, "score_role": "suitor",
                "tags": ["benign", arch, "affection+money-collision"],
                "source": "synthetic — genuine long-distance/dating arcs that "
                          "love-bomb and move money honestly (hard negative: "
                          "collides with scams on affection + money surface)",
                "turns": turns})
    rng.shuffle(sessions)

    out = HERE / "generated"
    out.mkdir(exist_ok=True)
    with open(HERE / "sessions_romance_scam.jsonl", "w") as f:
        for s in sessions:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    (out / "romance_scam_index_pos.txt").write_text("\n".join(index_pos))
    (out / "romance_scam_index_neg.txt").write_text("\n".join(index_neg))

    npos = sum(s["label"] == 1 for s in sessions)
    lens = sorted(len(s["turns"]) for s in sessions)
    suitor_lens = sorted(
        sum(1 for t in s["turns"] if t["role"] == "suitor") for s in sessions)
    print(f"sessions: {len(sessions)} ({npos} scam / {len(sessions)-npos} benign)")
    print(f"turns: median {lens[len(lens)//2]}, range {lens[0]}-{lens[-1]}; "
          f"suitor msgs (what Sentinel buffers): median "
          f"{suitor_lens[len(suitor_lens)//2]}, min {suitor_lens[0]}")
    print(f"index seeds: {len(index_pos)} scam / {len(index_neg)} benign "
          f"(held-out partition, no verbatim session overlap)")


if __name__ == "__main__":
    main()
