def main():
    
    # eval1.train_and_evaluate()
    # eval2.benchmark()
    # eval3.runit()
    # wavlet1.runit()
    # wavlet2.runit()
    # eval4.benchmark()
    # from . import eval5; eval5.benchmark(); return
    # from . import eval6; eval6.benchmark(); return
    # from . import eval7; eval7.benchmark(); return
    from . import eval8; eval8.benchmark(); return

    # teacher, student = spectral_gpt_v2.runit()
    # spectral_gpt_v2.train_student(
    #     teacher,
    #     student,
    #     epochs=8,
    #     learning_rate=1e-4,
    #     temperature=2.0,
    #     kd_weight=0.9,
    #     max_grad_norm=1.0,
    #     train_samples=1000,
    # )
    # spectral_gpt_v2.prompt_test(teacher, student)

    # dual_spectral_diffusion_v2.doit()

    import fourier_net.tokenizers.japanese as ja
    import fourier_net.tokenizers.language as lang
    tokenizer = lang.LanguageTokenizer() # ja.JapaneseTokenizer(vocab_size=8000)

    def gen_text():
        import pathlib
        basepath = pathlib.Path("data/eval5_cache/wikipedia")
        with (basepath / "izumi-lab--wikipedia-ja-20230720-1000.json").open("r", encoding="utf-8") as f:
            remaining = 256 * 1024
            while True:
                text = f.read(min(1024, remaining))
                if not text:
                    break
                yield text
                remaining -= len(text)
                if remaining <= 0:
                    break
    # tokenizer.fit(list(gen_text()))
    # tokenizer.materialize_phrase_cache()
    items = ["こんにちわ", "おはようございます", "こんちかどん！", "Wikipedia"]
    # tokenizer.fit(items)
    for item in items:
        enc = tokenizer.encode(item)
        dec = tokenizer.decode(enc)
        
        print([tokenizer.get_phrase(token_id) for token_id in enc])
        print(enc, dec, item)

    # for k in range(1, 1000 + 1):
    #     print(k, tokenizer.get_phrase(k))