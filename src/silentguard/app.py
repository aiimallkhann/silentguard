from silentguard import SilentGuard

texts = [
    "BUY FREE CRYPTO NOW [http://scam.com](http://scam.com)",
    "CLICK HERE CLAIM FREE MONEY [http://win.biz](http://win.biz)",
    "Hi, can we reschedule our meeting to Tuesday?",
    "Thanks for sending the project report yesterday.",
]
labels = [1, 1, 0, 0]

guard = SilentGuard(review_threshold=0.4, block_threshold=0.7).fit(texts, labels)

result = guard.check("CLAIM FREE CRYPTO [http://spam.org](http://spam.org)", elapsed_ms=2000)
print(result)
# CheckResult(score=..., action='block', reasons=('contains_url', 'high_uppercase', ...))

guard.save("silentguard_model.json")
loaded = SilentGuard.load("silentguard_model.json")