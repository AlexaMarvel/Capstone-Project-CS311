# CS Study Question Classifier (`distilbert-base-uncased`)

This project tests whether distilbert-base-uncased can classify computer science study questions across three core subfields: Programming, Machine Learning, and Data Science. Automated routing helps organize study notes, tag tutoring forums, and build adaptive quiz banks, but shared vocabulary, like Python, arrays, algorithms, and functions, makes short-text classification non-trivial.
To test this, I built a balanced dataset of 201 computer science questions (cs_questions_dataset.csv) combining self-authored questions with AI-assisted generation, with exactly 67 questions per class:
Programming (67 questions): Data structures, memory management, object-oriented design, concurrency, networking, version control, and software debugging.
Machine Learning (67 questions): Neural network optimization, regularization, Transformers, ensemble methods, loss functions, and model evaluation metrics.
Data Science (67 questions): Exploratory data analysis, pandas data wrangling, statistical hypothesis testing, data visualization, and experimental bias.
To prevent data leakage and keep class ratios consistent across every stage, I used a two-step stratified split (random_state=42): 141 training questions (47 per class, 70.1%), 30 validation questions (10 per class, 14.9%), and 30 held-out test questions (10 per class, 14.9%).
