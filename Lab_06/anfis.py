
import itertools
import numpy as np
import tensorflow as tf


class ANFIS(tf.keras.Model):

    def __init__(self, n_inputs=3, n_mfs=3):
        super().__init__()

        self.n_inputs = n_inputs
        self.n_mfs = n_mfs
        self.n_rules = n_mfs ** n_inputs

        initial_centers = np.tile(
            np.linspace(0, 1, n_mfs),
            (n_inputs, 1)
        ).astype(np.float32)

        self.centers = self.add_weight(
            name="centers",
            shape=(n_inputs, n_mfs),
            initializer=tf.constant_initializer(
                initial_centers
            ),
            trainable=True
        )

        self.log_sigmas = self.add_weight(
            name="log_sigmas",
            shape=(n_inputs, n_mfs),
            initializer=tf.constant_initializer(
                np.log(0.25)
            ),
            trainable=True
        )

        rules = list(
            itertools.product(
                range(n_mfs),
                repeat=n_inputs
            )
        )

        self.rules = tf.constant(
            rules,
            dtype=tf.int32
        )

        self.consequents = self.add_weight(
            name="consequents",
            shape=(self.n_rules, n_inputs + 1),
            initializer="glorot_uniform",
            trainable=True
        )

    def membership_functions(self, x):

        x = tf.expand_dims(x, axis=-1)

        sigmas = tf.exp(self.log_sigmas) + 1e-6

        return tf.exp(
            -0.5 * tf.square(
                (x - self.centers) / sigmas
            )
        )

    def call(self, inputs):

        # Шар 1. Фазифікація
        memberships = self.membership_functions(
            inputs
        )

        # Шар 2. Обчислення ваг нечітких правил
        firing_strengths = []

        for i in range(self.n_inputs):

            selected = tf.gather(
                memberships[:, i, :],
                self.rules[:, i],
                axis=1
            )

            firing_strengths.append(selected)

        weights = tf.reduce_prod(
            tf.stack(firing_strengths, axis=-1),
            axis=-1
        )

        # Шар 3. Нормалізація ваг
        normalized_weights = tf.math.divide_no_nan(
            weights,
            tf.reduce_sum(
                weights,
                axis=1,
                keepdims=True
            )
        )

        # Шар 4. Лінійні функції Сугено
        extended_inputs = tf.concat(
            [
                inputs,
                tf.ones_like(inputs[:, :1])
            ],
            axis=1
        )

        rule_outputs = tf.matmul(
            extended_inputs,
            self.consequents,
            transpose_b=True
        )

        weighted_outputs = (
            normalized_weights * rule_outputs
        )

        output = tf.reduce_sum(
            weighted_outputs,
            axis=1,
            keepdims=True
        )

        return output


if __name__ == "__main__":

    tf.keras.utils.set_random_seed(11)

    model = ANFIS()

    test_input = tf.constant(
        [[0.5, 0.5, 0.5]],
        dtype=tf.float32
    )

    prediction = model(test_input)

    print("=== АРХІТЕКТУРА ANFIS ===")
    print("Кількість входів:", model.n_inputs)
    print("Кількість виходів: 1")
    print("Кількість функцій на один вхід:", model.n_mfs)
    print("Загальна кількість функцій: 9")
    print("Кількість нечітких правил:", model.n_rules)
    print("Кількість шарів ANFIS: 5")

    print("\n=== ПАРАМЕТРИ МЕРЕЖІ ===")
    print("Центри функцій:", model.centers.shape)
    print("Параметри ширини:", model.log_sigmas.shape)
    print("Коефіцієнти Сугено:", model.consequents.shape)
    print("Загальна кількість параметрів:", model.count_params())

    print("\n=== ПЕРЕВІРКА ПРАЦЕЗДАТНОСТІ ===")
    print("Вхідні дані:", test_input.numpy())
    print("Вихід мережі:", prediction.numpy())

    print("\n=== СТРУКТУРА МОДЕЛІ ===")
    model.summary()
