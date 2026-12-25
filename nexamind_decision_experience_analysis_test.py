from nexamind_decision_experience_analysis_engine import (
    NexaMindDecisionExperienceAnalysisEngine
)


def run_tests():
    print("\n=== Decision Experience Analysis Tests ===")

    engine = NexaMindDecisionExperienceAnalysisEngine()

    lessons = [
        {
            "question": "Python দিয়ে AI তৈরি",
            "decision": "Python",
            "outcome": "successful",
            "lesson": "Python দিয়ে AI তৈরি সফল হয়েছে"
        },
        {
            "question": "Machine Learning শেখা",
            "decision": "Python",
            "outcome": "successful",
            "lesson": "নিয়মিত অনুশীলন সফলতার জন্য গুরুত্বপূর্ণ"
        },
        {
            "question": "নতুন প্রযুক্তি নির্বাচন",
            "decision": "Java",
            "outcome": "unsuccessful",
            "lesson": "আগে পরীক্ষা করা প্রয়োজন"
        },
        {
            "question": "প্রকল্প পরিকল্পনা",
            "decision": "Research",
            "outcome": "neutral",
            "lesson": "আরও তথ্য প্রয়োজন"
        }
    ]

    result = engine.analyze(lessons)

    assert result["success"]
    print("PASS: Experience Analysis")

    assert result["total_experiences"] == 4
    assert result["successful"] == 2
    assert result["unsuccessful"] == 1
    assert result["neutral"] == 1
    print("PASS: Outcome Statistics")

    assert result["success_rate"] == 50.0
    print("PASS: Success Rate Calculation")

    assert result["most_common_decisions"][0]["decision"] == "Python"
    assert result["most_common_decisions"][0]["frequency"] == 2
    print("PASS: Common Decision Analysis")

    assert len(result["frequent_keywords"]) > 0
    print("PASS: Keyword Analysis")

    assert len(result["recent_lessons"]) == 4
    print("PASS: Recent Lessons")

    summary = engine.get_summary()
    assert summary["total_experiences"] == 4
    print("PASS: Summary Retrieval")

    status = engine.get_status()
    assert status["total_analyses"] == 1
    assert status["analysis_available"]
    print("PASS: Engine Status")

    invalid = engine.analyze("invalid data")
    assert not invalid["success"]
    print("PASS: Invalid Input Rejection")

    empty = engine.analyze([])
    assert empty["success"]
    assert empty["total_experiences"] == 0
    assert empty["success_rate"] == 0.0
    print("PASS: Empty Experience Handling")

    assert engine.reset()
    assert engine.get_status()["total_analyses"] == 0
    assert not engine.get_status()["analysis_available"]
    print("PASS: Engine Reset")

    print("\n=== ১১/১১ EXPERIENCE ANALYSIS TESTS PASSED ===")


if __name__ == "__main__":
    run_tests()
