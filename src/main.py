import numpy as np
import tensorflow as tf
from typing import List, Tuple

class FederatedLearningModel:
    def __init__(self, global_model: tf.keras.Model, client_models: List[tf.keras.Model]):
        self.global_model = global_model
        self.client_models = client_models
        self.num_clients = len(client_models)

    def train_global_model(self, client_data: List[Tuple[np.ndarray, np.ndarray]], num_rounds: int, learning_rate: float):
        for _ in range(num_rounds):
            grads = self.compute_gradients(client_data)
            self.update_global_model(grads, learning_rate)
            self.update_client_models()

    def compute_gradients(self, client_data: List[Tuple[np.ndarray, np.ndarray]]) -> List[tf.Tensor]:
        grads = [tf.zeros_like(v) for v in self.global_model.trainable_variables]
        for X, y in client_data:
            with tf.GradientTape() as tape:
                y_pred = self.global_model(X, training=True)
                loss = tf.keras.losses.mean_squared_error(y, y_pred)
            grad = tape.gradient(loss, self.global_model.trainable_variables)
            grads = [g + dg for g, dg in zip(grads, grad)]
        return [g / self.num_clients for g in grads]

    def update_global_model(self, grads: List[tf.Tensor], learning_rate: float):
        self.global_model.optimizer.apply_gradients(zip(grads, self.global_model.trainable_variables))

    def update_client_models(self):
        for client_model in self.client_models:
            client_model.set_weights(self.global_model.get_weights())
