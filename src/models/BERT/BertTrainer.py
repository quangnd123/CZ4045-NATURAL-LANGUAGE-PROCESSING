# Tensorflow, numpy, sklearn libs
import numpy as np
import tensorflow_addons as tfa
from keras.callbacks import EarlyStopping, ModelCheckpoint
import tensorflow as tf
from sklearn.utils import class_weight

# transformers libs
from transformers import BertTokenizer, TFBertForSequenceClassification
from transformers import InputExample, InputFeatures

from src.models.Trainer import Trainer


class BERTTrainer(Trainer):
    def __init__(self):
        self.model = None
        self.max_length = 128
        self.n_classes = 3
        self.model_path = "models/BERT/"
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    '''
        Train model
    '''
    def train(self, train_df, val_df):
        # convert train and val data to suitable format
        train_InputExamples = self.convert_data_to_examples(train_df, "Comment", "Sentiment")
        validation_InputExamples = self.convert_data_to_examples(val_df, "Comment", "Sentiment")

        train_data = self.convert_examples_to_tf_dataset(list(train_InputExamples), self.tokenizer)
        train_data = train_data.shuffle(100).batch(32).repeat(2)

        validation_data = self.convert_examples_to_tf_dataset(list(validation_InputExamples), self.tokenizer)
        validation_data = validation_data.batch(32)

        # get class weights
        class_weights = class_weight.compute_class_weight(class_weight='balanced', classes=np.unique(train_df["Sentiment"]), y=train_df["Sentiment"])
        class_weights = dict(zip(np.unique(train_df["Sentiment"]), class_weights))

        # load base bert model
        self.model = TFBertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=self.n_classes)

        # set up model call back to save best model
        cb_getbest = ModelCheckpoint(
            filepath=self.model_path,
            save_weights_only=True,
            monitor='val_loss',
            mode='min',
            save_best_only=True)

        # set up call back for early stopping
        cb_earlystopping = EarlyStopping(monitor='val_loss', patience=3)

        # compile model
        self.compile_model()

        # train model
        hist = self.model.fit(
                train_data, 
                epochs=20, 
                batch_size=32,
                class_weight=class_weights,
                use_multiprocessing=True,
                callbacks = [cb_earlystopping, cb_getbest],
                validation_data=validation_data,
                verbose=2
                )

        return hist 

    '''
        Evaluate model
    '''
    def evaluate(self, test_df) -> dict:
        # convert data to suitable format
        test_InputExamples = self.convert_data_to_examples(test_df, "Comment", "Sentiment")
        test_data = self.convert_examples_to_tf_dataset(list(test_InputExamples), self.tokenizer)
        test_data = test_data.batch(32)

        # load model
        self.model = TFBertForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=self.n_classes)
        best_ckpt_folder = tf.train.latest_checkpoint(self.model_path)
        self.model.load_weights(best_ckpt_folder)

        # compile model
        self.compile_model()

        # evaluate
        evaluation = self.model.evaluate(test_data)
        evaluation_dict = {
                            "loss": evaluation[0],
                            "accuracy": evaluation[1],
                            "sparse_categorical_crossentropy": evaluation[2],
                            "f1": evaluation[3]
                        }
        return evaluation_dict

    '''
        Convert dataframe into examples
    '''
    def convert_data_to_examples(self, df_to_trf, DATA_COLUMN, LABEL_COLUMN): 
        transformed_input_example = df_to_trf.apply(lambda x: InputExample(guid=None, # Globally unique ID for bookkeeping, unused in this case
                                                                text_a = x[DATA_COLUMN], 
                                                                text_b = None,
                                                                label = x[LABEL_COLUMN]), axis = 1)
        
        return transformed_input_example

    '''
        Convert examples into a tensorflow dataset. This is so that 
        it will be able to fit in the BERT model.
    '''
    def convert_examples_to_tf_dataset(self, examples, tokenizer):
        features = [] # holds InputFeatures to be converted later

        for e in examples:
            # tokenize
            input_dict = tokenizer.encode_plus(
                e.text_a,
                add_special_tokens=True,
                max_length=self.max_length, # truncates if len(s) > max_length
                return_token_type_ids=True,
                return_attention_mask=True,
                padding='max_length', # pads to the right by default # CHECK THIS for pad_to_max_length
                truncation=True
            )

            input_ids, token_type_ids, attention_mask = (input_dict["input_ids"],
                input_dict["token_type_ids"], input_dict['attention_mask'])

            features.append(
                InputFeatures(
                    input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids, label=e.label
                )
            )

        def gen():
            for f in features:
                yield (
                    {
                        "input_ids": f.input_ids,
                        "attention_mask": f.attention_mask,
                        "token_type_ids": f.token_type_ids,
                    },
                    f.label,
                )

        return tf.data.Dataset.from_generator(
            gen,
            ({"input_ids": tf.int32, "attention_mask": tf.int32, "token_type_ids": tf.int32}, tf.int64),
            (
                {
                    "input_ids": tf.TensorShape([None]),
                    "attention_mask": tf.TensorShape([None]),
                    "token_type_ids": tf.TensorShape([None]),
                },
                tf.TensorShape([]),
            ),
        )

    '''
        Compile model
    '''
    def compile_model(self):
        self.model.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-5, epsilon=1e-08, clipnorm=1.0), 
                    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), 
                    metrics=[
                        tf.keras.metrics.SparseCategoricalAccuracy('accuracy'), 
                        tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                        tfa.metrics.F1Score(name="f1", num_classes=self.n_classes, average='micro', threshold=0.5)
                        ]
                    )