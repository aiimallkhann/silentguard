from pathlib import Path

from silentguard import SilentGuard

TRAINING_DATA: list[tuple[str, int]] = [
    ("BUY FREE CRYPTO NOW http://scam.com", 1),
    ("CLICK HERE CLAIM FREE MONEY WINNER http://win.biz", 1),
    ("URGENT FREE BITCOIN PRIZE CLAIM NOW http://bit.ly/x", 1),
    ("LIMITED OFFER WIN FREE CASH http://cash.net", 1),
    ("FREE BONUS CRYPTO INVESTMENT http://invest.io", 1),
    ("CONGRATULATIONS YOU WON A FREE IPHONE CLICK http://prize.co", 1),
    ("EARN 5000 DOLLARS DAILY WORKING FROM HOME http://fastcash.org", 1),
    ("CHEAP SEO BACKLINKS RANK NUMBER ONE GOOGLE http://seo-spam.net", 1),
    ("ACT NOW EXCLUSIVE CASINO BONUS FREE SPINS http://betwin.io", 1),
    ("MAKE MONEY FAST GUARANTEED CRYPTO RETURNS http://moon.biz", 1),
    ("VERIFY YOUR BANK ACCOUNT IMMEDIATELY http://phish-login.com", 1),
    ("HOT SINGLES IN YOUR AREA CLICK NOW http://meetnow.xyz", 1),
    ("FREE GIFT CARD CLAIM BEFORE MIDNIGHT http://reward.cc", 1),
    ("DOUBLE YOUR BITCOIN IN 24 HOURS http://btc-double.io", 1),
    ("SPECIAL DISCOUNT BUY CHEAP MEDS ONLINE http://rxdeal.net", 1),
    ("URGENT WIRE TRANSFER LOTTERY WINNER CLAIM http://lotto.org", 1),
    ("Hi, can we reschedule our meeting to Tuesday afternoon?", 0),
    ("Thanks for sending over the project report yesterday.", 0),
    ("Let me know when you are available for a quick call.", 0),
    ("Here are the notes from our database systems lecture.", 0),
    ("Could you review my pull request when you have a moment?", 0),
    ("I had a question about the pricing listed on your website.", 0),
    ("We would love to collaborate on the upcoming design sprint.", 0),
    ("Please find the invoice details attached for last month.", 0),
    ("Do you offer student discounts for annual subscriptions?", 0),
    ("Great article on Python packaging, thanks for sharing it.", 0),
    ("Our team is looking for a backend developer for Q2.", 0),
    ("Can you confirm if my order shipped earlier this week?", 0),
    ("Just following up on the email I sent on Monday.", 0),
    ("Looking forward to hearing your feedback on the draft.", 0),
    ("Thanks again for your help debugging the deployment issue.", 0),
    ("What are your support hours during the weekend?", 0),
]


def main() -> None:
    texts = [text for text, _ in TRAINING_DATA]
    labels = [label for _, label in TRAINING_DATA]

    guard = SilentGuard(review_threshold=0.4, block_threshold=0.7).fit(texts, labels)

    output_path = Path("artifacts/model.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    guard.save(output_path)

    print(f"Saved model to {output_path} (vocab={len(guard.vectorizer.vocab)})")


if __name__ == "__main__":
    main()