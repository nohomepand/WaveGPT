from . import eval1, eval2, eval3, wavlet1, wavlet2, spectral_gpt_v2

def main():
    # eval1.train_and_evaluate()
    # eval2.benchmark()
    # eval3.runit()
    # wavlet1.runit()
    # wavlet2.runit()

    teacher, student = spectral_gpt_v2.runit()
    spectral_gpt_v2.train_student(teacher, student, epochs=8)  # 既定でデータを読み込み、学習済みキャッシュを保存
    spectral_gpt_v2.prompt_test(teacher, student)

