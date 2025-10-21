import re
from transformers import pipeline

def split_text(text):
    """Разделяет текст на абзацы и очищает их"""
    paragraphs = re.split(r'\n+', text)
    return [p.strip() for p in paragraphs if len(p.strip()) > 0]

def summarize_paragraphs(paragraphs, summarizer, max_length=80, min_length=20):
    """Суммаризует каждый абзац по отдельности"""
    summaries = []
    for para in paragraphs:
        result = summarizer(para, max_length=max_length, min_length=min_length, do_sample=False)
        summaries.append(result[0]['summary_text'])
    return summaries

def final_summary(text, summarizer, max_length=150, min_length=50):
    """Финальная суммаризация объединённого текста"""
    result = summarizer(text, max_length=max_length, min_length=min_length, do_sample=False)
    return result[0]['summary_text']

def control_length(original_text, summary_text, summarizer):
    """
    Контроль длины итогового текста:
    - итоговый текст должен быть <20% от исходного
    - при необходимости сокращается или расширяется
    """
    orig_len = len(original_text.split())
    summ_len = len(summary_text.split())
    ratio = summ_len / orig_len

    print(f"Длина оригинала: {orig_len} слов")
    print(f"Длина пересказа: {summ_len} слов")
    print(f"Отношение длины: {ratio:.2f}")

    # Если пересказ слишком длинный (>20%) — ужимаем
    while ratio > 0.20:
        summary_text = summarizer(
            summary_text, 
            max_length=int(summ_len * 0.8), 
            min_length=20, 
            do_sample=False
        )[0]['summary_text']
        summ_len = len(summary_text.split())
        ratio = summ_len / orig_len
        print(f"Сжатие... новая длина: {summ_len} слов, отношение: {ratio:.2f}")

    # Если пересказ слишком короткий (<15%) — расширяем
    while ratio < 0.15:
        summary_text = summarizer(
            "Раскройте подробнее: " + summary_text, 
            max_length=int(summ_len * 1.2), 
            min_length=20, 
            do_sample=False
        )[0]['summary_text']
        summ_len = len(summary_text.split())
        ratio = summ_len / orig_len
        print(f"Расширение... новая длина: {summ_len} слов, отношение: {ratio:.2f}")

    return summary_text

if __name__ == "__main__":
    # Синтетическая транскрипция для примера
    text = """
    Artificial intelligence (AI) has become one of the most transformative technologies of the 21st century. 
    It impacts nearly every industry, from healthcare and finance to transportation and entertainment. 
    AI systems are capable of learning from vast amounts of data, identifying patterns, and making predictions that often surpass human capabilities.

    However, the rapid advancement of AI also raises ethical and societal concerns. 
    Issues such as job displacement, data privacy, algorithmic bias, and autonomous decision-making need careful consideration. 
    Governments and organizations around the world are working on establishing regulations and guidelines to ensure that AI development is safe, transparent, and beneficial to society.

    In addition to ethical considerations, AI presents technical challenges. 
    Building models that are robust, explainable, and energy-efficient requires cutting-edge research and collaboration across disciplines. 
    Despite these challenges, AI continues to evolve, promising innovations that could improve quality of life, enhance productivity, and solve complex global problems.
    """

    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")

    # Итерационный процесс суммаризации
    paragraphs = split_text(text)
    partial_summaries = summarize_paragraphs(paragraphs, summarizer)
    combined_text = " ".join(partial_summaries)
    summary = final_summary(combined_text, summarizer)
    summary = control_length(text, summary, summarizer)

    print("\n✨ Итоговый пересказ:\n", summary)
