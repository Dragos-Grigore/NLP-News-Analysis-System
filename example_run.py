from src.final_pipeline.classification import classif
from src.final_pipeline.summarization import summary
import pandas as pd
from src.preprocessing.cleaner import clean_text_summar,clean_text,stem_text




def main():
    """
        runs the full inference pipeline: loads the input text, performs classification, and generates the summary    
    """

    search="""On a quiet autumn morning, Andrei discovered an old letter hidden in a dusty book in his grandfather's library. He didn't know who had written it, but each line seemed to speak directly to his soul. Curious, he decided to follow the cryptic clues in the message, which lead him to places he would never visit again. Along the way, he met people who seemed to know more than they were letting on, and each conversation deepened his mystery. In a forgotten village, an old woman offered him a rusty key without giving him any explanation. Andrei felt the pieces begin to fit together, although he still didn't understand the full picture. In the evening, arriving in front of an abandoned house, he realized that the journey indicated in the letter ended there. With his heart beating fast, he opened the door using the key he had received. Inside, he found a diary that revealed the story of a forgotten ancestor and a decision that would change the fate of the family. Each page made him rethink his own choices and direction in life. In that moment, Andrei understood that it was not chance that had brought him there, but an unseen legacy. When he left the house, he was no longer that man, but someone ready to write his own chapter."""
    #search=100      #decomment this line if you want to use an article from the dataset
    df=pd.read_parquet(r"..\Project\data\preprocessed\dataset_balanced.parquet")
    if type(search)==int:
        text1=df.iloc[search]["text_clean_stem"]
        text2=df.iloc[search]["text_clean_summar"]
    elif type(search)==str:
        text=search
        text1=clean_text(text)
        text1=stem_text(text1)
        text2=clean_text_summar(text)
    classif(text1)
    summary(text2)

if __name__ == "__main__":
    main()