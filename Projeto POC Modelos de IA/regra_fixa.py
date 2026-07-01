import numpy as np

CLASS_NAMES = ["Baixo (0-49)", "Medio (50-74)", "Alto (75-100)"]


def classificar_regra(gaming_hours, study_hours, attendance, addiction_score):
   
    if study_hours >= 6.5 and attendance >= 75:
        return 2, "study_hours >= 6.5 E attendance >= 75 -> Alto"
    if gaming_hours >= 6 and study_hours < 3 and addiction_score >= 10:
        return 0, "gaming_hours >= 6 E study_hours < 3 E addiction_score >= 10 -> Baixo"
    if study_hours < 2.5 and attendance < 70:
        return 0, "study_hours < 2.5 E attendance < 70 -> Baixo"
    return 1, "demais casos -> Medio"


def classificar_df(df) -> np.ndarray:
    return np.array(
        [
            classificar_regra(
                row.gaming_hours, row.study_hours, row.attendance, row.addiction_score
            )[0]
            for row in df.itertuples()
        ]
    )
