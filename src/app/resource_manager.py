class ResourceManager:
    def __init__(self):
        self.resources = {
            "global": {
                "desc": "International Suicide Prevention",
                "contact": "befrienders.org"
            },
            "US": {
                "desc": "National Suicide Prevention Lifeline (USA)",
                "contact": "988"
            },
            "IN": {
                "desc": "Vandrevala Foundation (India)",
                "contact": "1860-266-2345 / 1800-233-3330"
            },
            "emergency": {
                "desc": "Emergency Services",
                "contact": "911 (US) / 112 (EU) / 100 (IN)"
            }
        }
        
    def get_help_message(self, context_keywords=None):
        """
        Returns a formatted string of resources based on context.
        """
        msg = []
        msg.append("=== MENTAL HEALTH RESOURCES ===")
        msg.append("You are not alone. Help is available.")
        
        # In a real app, we could detect country from IP or settings.
        # For now, show US and India as defaults + Emergency.
        
        for region, data in self.resources.items():
             msg.append(f"- {data['desc']}: {data['contact']}")
             
        msg.append("===============================")
        return "\n".join(msg)
