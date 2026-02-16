// src/lib/sentiment.ts
export function analyzeSentiment(text: string): 'negative' | 'positive' | 'neutral' {
  const lower = text.toLowerCase().trim();
  
  // Support-specific negative triggers (weighted)
  const criticalNegative = [
    'urgent', 'critical', 'emergency', 'asap', 'immediately', 'now',
    'blocked', 'locked', 'crash', 'broken', 'fail', 'error 500',
    'refund', 'cancel subscription', 'charge twice', 'stolen', 'hacked',
    'data loss', 'corrupted', 'disappeared', 'gone', 'missing'
  ];
  
  const moderateNegative = [
    'problem', 'issue', 'bug', 'frustrated', 'angry', 'annoyed',
    'disappointed', 'terrible', 'awful', 'worst', 'hate', 'broken',
    'slow', 'lag', 'timeout', 'not working', "can't", "won't", 'wont',
    'unable', 'failed', 'error', 'buggy', 'glitch'
  ];
  
  // Positive triggers
  const positive = [
    'thank', 'thanks', 'amazing', 'great', 'excellent', 'love',
    'awesome', 'fantastic', 'helpful', 'appreciate', 'wonderful',
    'perfect', 'smooth', 'easy', 'quick', 'fast', 'resolved',
    'fixed', 'solved', 'impressed', 'recommend'
  ];
  
  // Check for critical negative first (overrides everything)
  if (criticalNegative.some(word => lower.includes(word))) {
    return 'negative';
  }
  
  // Check negative vs positive balance
  const negativeCount = moderateNegative.filter(word => lower.includes(word)).length;
  const positiveCount = positive.filter(word => lower.includes(word)).length;
  
  if (negativeCount > positiveCount + 1) return 'negative';
  if (positiveCount > negativeCount) return 'positive';
  return 'neutral';
}