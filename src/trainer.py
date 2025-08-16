from tensorflow.keras.callbacks import ModelCheckpoint

class Trainer:
    def __init__(self, model, save_path="models/saved_model.h5"):
        self.model = model
        self.save_path = save_path

    def train(self, X_train, X_val, y_train, y_val, epochs=10, batch_size=32):
        checkpoint = ModelCheckpoint(self.save_path, monitor='val_accuracy', save_best_only=True)
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[checkpoint]
        )
        return history
