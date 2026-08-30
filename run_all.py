from oblivion.reports import reproduce
if __name__ == "__main__":
    tables, figures = reproduce()
    print(f"OBLIVION reproduction complete: {len(tables)} tables, {len(figures)} figures")
