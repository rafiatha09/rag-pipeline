from enum import StrEnum


class DataCategory(StrEnum):
    BLOGS = "blogs"
    NEWS = "news"
    GITHUB = "github"
    RESEARCH_PAPERS = "research_papers"
    JOB_POSTINGS = "job_postings"
    QUERIES = "queries"

    @classmethod
    def source_categories(cls) -> tuple["DataCategory", ...]:
        return (
            cls.BLOGS,
            cls.NEWS,
            cls.GITHUB,
            cls.RESEARCH_PAPERS,
            cls.JOB_POSTINGS,
        )
