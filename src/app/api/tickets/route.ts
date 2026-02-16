import { NextResponse } from 'next/server';
import { analyzeSentiment } from '@/lib/sentiment';

// DIRECTLY IMPORT PRISMA CLIENT (no lazy init)
import { PrismaClient } from '@prisma/client';
const prisma = new PrismaClient();

export async function POST(request: Request) {
  try {
    const { csvData } = await request.json();
    
    // Process the tickets
    const processedData = processTickets(csvData);
    
    // Save to database (CRITICAL: now with proper error handling)
    try {
      await saveToDatabase(processedData.tickets);
      console.log(`✅ Successfully saved ${processedData.tickets.length} tickets to database`);
    } catch (dbError) {
      console.error('❌ Database save failed:', dbError);
      // Continue analysis even if DB fails
    }
    
    return NextResponse.json({
      success: true,
      data: processedData
    });
  } catch (error) {
    console.error('🔥 Processing error:', error);
    return NextResponse.json(
      { success: false, error: 'Failed to process tickets' },
      { status: 500 }
    );
  }
}

// Process CSV tickets and analyze them
function processTickets(csvText: string) {
  // Split CSV into lines
  const lines = csvText.split('\n');
  
  // Skip header and parse tickets
  const tickets = lines.slice(1).map(line => {
    // Handle CSV with commas in quoted fields
    const columns = parseCSVLine(line);
    return {
      id: columns[0]?.trim() || '',
      customer: columns[1]?.trim() || '',
      subject: columns[2]?.trim() || '',
      description: columns[3]?.trim() || '',
      date: columns[4]?.trim() || ''
    };
  }).filter(ticket => ticket.id && ticket.description); // Remove empty rows
  
  // Analyze each ticket
  const analyzedTickets = tickets.map(ticket => {
    const sentiment = analyzeSentiment(ticket.description);
    const urgency = determineUrgency(ticket.description);
    const churnRisk = calculateChurnRisk(sentiment, urgency);
    
    return {
      ...ticket,
      sentiment,
      urgency,
      churnRisk,
      flagged: churnRisk === 'high'
    };
  });
  
  // Calculate stats
  const stats = {
    total: analyzedTickets.length,
    flagged: analyzedTickets.filter(t => t.flagged).length,
    critical: analyzedTickets.filter(t => t.urgency === 'critical').length,
    negativeSentiment: analyzedTickets.filter(t => t.sentiment === 'negative').length
  };
  
  return {
    tickets: analyzedTickets,
    stats,
    summary: `Analyzed ${stats.total} tickets. ${stats.flagged} flagged as high risk.`
  };
}

// Parse CSV line (handles commas in quoted fields)
function parseCSVLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;
  
  for (let i = 0; i < line.length; i++) {
    const char = line[i];
    
    if (char === '"') {
      inQuotes = !inQuotes;
    } else if (char === ',' && !inQuotes) {
      result.push(current);
      current = '';
    } else {
      current += char;
    }
  }
  
  result.push(current);
  return result;
}

// Determine urgency level
function determineUrgency(description: string): 'critical' | 'high' | 'low' {
  const text = description.toLowerCase();
  
  if (text.includes('urgent') || text.includes('critical') || text.includes('emergency') || 
      text.includes('asap') || text.includes('immediately')) {
    return 'critical';
  }
  if (text.includes('important') || text.includes('quick') || text.includes('soon') || 
      text.includes('problem') || text.includes('issue')) {
    return 'high';
  }
  return 'low';
}

// Calculate churn risk
function calculateChurnRisk(sentiment: string, urgency: string): 'high' | 'medium' | 'low' {
  if (sentiment === 'negative' && urgency === 'critical') return 'high';
  if (sentiment === 'negative' && urgency === 'high') return 'high';
  if (sentiment === 'negative' || urgency === 'critical') return 'medium';
  if (urgency === 'high') return 'medium';
  return 'low';
}

// Save results to database
async function saveToDatabase(tickets: any[]) {
  try {
    for (const ticket of tickets) {
      await prisma.supportTicket.upsert({
        where: { id: ticket.id },
        update: {
          customerId: ticket.customer,
          subject: ticket.subject,
          description: ticket.description,
          sentiment: ticket.sentiment,
          urgency: ticket.urgency,
          churnRisk: ticket.churnRisk,
          flagged: ticket.flagged,
          analyzedAt: new Date()
        },
        create: {
          id: ticket.id,
          customerId: ticket.customer,
          subject: ticket.subject,
          description: ticket.description,
          sentiment: ticket.sentiment,
          urgency: ticket.urgency,
          churnRisk: ticket.churnRisk,
          flagged: ticket.flagged,
          analyzedAt: new Date()
        }
      });
    }
  } catch (error) {
    console.error('Database save error:', error);
    throw error;
  }
}