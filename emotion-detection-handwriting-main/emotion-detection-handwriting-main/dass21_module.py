
class DASS21Survey:
    """
    Handles the logic for the DASS-21 Questionnaire.
    Scores 21 items to assess Depression, Anxiety, and Stress.
    """
    def __init__(self):
        # Questions mapping to subscales (1-based index from official DASS doc)
        # Python list index will be i-1
        self.question_map = {
            "depression": [3, 5, 10, 13, 16, 17, 21],
            "anxiety": [2, 4, 7, 9, 15, 19, 20],
            "stress": [1, 6, 8, 11, 12, 14, 18]
        }
        
        self.questions = [
            "1. I found it hard to wind down",
            "2. I was aware of dryness of my mouth",
            "3. I couldn't seem to experience any positive feeling at all",
            "4. I experienced breathing difficulty (e.g. excessively rapid breathing, breathlessness in the absence of physical exertion)",
            "5. I found it difficult to work up the initiative to do things",
            "6. I tended to over-react to situations",
            "7. I experienced trembling (e.g. in the hands)",
            "8. I felt that I was using a lot of nervous energy",
            "9. I was worried about situations in which I might panic and make a fool of myself",
            "10. I felt that I had nothing to look forward to",
            "11. I found myself getting agitated",
            "12. I found it difficult to relax",
            "13. I felt down-hearted and blue",
            "14. I was intolerant of anything that kept me from getting on with what I was doing",
            "15. I felt I was close to panic",
            "16. I was unable to become enthusiastic about anything",
            "17. I felt I wasn't worth much as a person",
            "18. I felt that I was rather touchy",
            "19. I was aware of the action of my heart in the absence of physical exertion (e.g. sense of heart rate increase, heart missing a beat)",
            "20. I felt scared without any good reason",
            "21. I felt that life was meaningless"
        ]

        self.severity_chart = {
            "depression": [(0, 9, "Normal"), (10, 13, "Mild"), (14, 20, "Moderate"), (21, 27, "Severe"), (28, 100, "Extremely Severe")],
            "anxiety": [(0, 7, "Normal"), (8, 9, "Mild"), (10, 14, "Moderate"), (15, 19, "Severe"), (20, 100, "Extremely Severe")],
            "stress": [(0, 14, "Normal"), (15, 18, "Mild"), (19, 25, "Moderate"), (26, 33, "Severe"), (34, 100, "Extremely Severe")]
        }

    def calculate_scores(self, responses):
        """
        Computes the final DASS-21 scores based on a list of 21 responses (0-3).
        Responses list must be aligned with questions 1-21.
        """
        if len(responses) != 21:
            raise ValueError("Expected 21 responses.")

        final_scores = {}
        
        for scale, indices in self.question_map.items():
            # Sum raw scores (indices are 1-based)
            raw_sum = sum([responses[i-1] for i in indices])
            
            # DASS-21 rule: Multiply by 2
            final_score = raw_sum * 2
            
            # Determine Severity
            severity = "Unknown"
            for low, high, label in self.severity_chart[scale]:
                if low <= final_score <= high:
                    severity = label
                    break
            
            final_scores[scale] = {
                "score": final_score,
                "severity": severity
            }
            
        return final_scores
