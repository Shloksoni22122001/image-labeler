from colab_train_fixed_cnn import FixedCaptchaTrainer


if __name__ == "__main__":
    trainer = FixedCaptchaTrainer(
        dataset_dir="image_labeler/captchas",
        csv_name="image_labeler/labels.csv",
        output_dir="models/fixed_captcha_cnn",
        epochs=60,
        batch_size=64,
        learning_rate=1e-3,
    )
    history = trainer.train()
    print("FINAL_HISTORY")
    print(history)
