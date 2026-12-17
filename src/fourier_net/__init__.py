from . import eval1, eval2, eval3, wavlet1, wavlet2, spectral_gpt_v2, eval4, eval5

def main():
    # eval1.train_and_evaluate()
    # eval2.benchmark()
    # eval3.runit()
    # wavlet1.runit()
    # wavlet2.runit()
    # eval4.benchmark()
    eval5.benchmark()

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
