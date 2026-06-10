import pandas as pd


class DataPreprocessor:

    def __init__(self, file_path):

        self.file_path = file_path
        self.df = None

    def load_data(self):

        self.df = pd.read_csv(
            self.file_path
        )

        return self

    def remove_duplicates(self):

        self.df.drop_duplicates(
            inplace=True
        )

        return self

    def handle_missing_values(self):

        numeric_cols = self.df.select_dtypes(
            include="number"
        ).columns

        for col in numeric_cols:

            self.df[col] = self.df[col].fillna(
                self.df[col].median()
            )

        return self

    def clean_data(self):

        return (
            self
            .remove_duplicates()
            .handle_missing_values()
        )

    def save_clean_data(
        self,
        output_path
    ):

        self.df.to_csv(
            output_path,
            index=False
        )

        return self

    def get_data(self):

        return self.df