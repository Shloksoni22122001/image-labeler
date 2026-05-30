from colab_train_crnn import CrnnCaptchaTrainer


if __name__ == "__main__":
    trainer = CrnnCaptchaTrainer(
        dataset_dir="image_labeler/captchas",
        csv_name="image_labeler/labels.csv",
        output_dir="models/crnn_captcha",
        epochs=40,
        batch_size=64,
        learning_rate=1e-3,
    )
    history = trainer.train()
    print("FINAL_HISTORY")
    print(history)
