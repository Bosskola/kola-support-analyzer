'use client';

import { useState } from 'react';
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Badge } from "@/components/ui/badge";
import { 
  MessageSquare, 
  Users, 
  Clock, 
  TrendingUp, 
  Zap, 
  Brain, 
  Upload,
  AlertCircle,
  CheckCircle
} from "lucide-react";
import { Alert, AlertDescription } from "@/components/ui/alert";

// Import Recharts for charts
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  Legend,
  PieChart,
  Pie,
  Cell,
  ResponsiveContainer
} from 'recharts';

export default function Home() {
  // State variables
  const [file, setFile] = useState<File | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [results, setResults] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [selectedFilter, setSelectedFilter] = useState<'all' | 'highRisk' | 'critical' | 'negative'>('all');

  // Handle CSV file selection
  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile) {
      setFile(selectedFile);
      setError(null);
    }
  };

  // Process the CSV file
  const handleCsvUpload = async () => {
    if (!file) {
      setError('Please select a CSV file first');
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      // Read file content
      const text = await file.text();
      
      // Send to API
      const response = await fetch('/api/tickets', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ csvData: text })
      });

      const data = await response.json();

      if (!data.success) {
        throw new Error(data.error || 'Failed to process tickets');
      }

      setResults(data.data);
      setSelectedFilter('all'); // Reset filter when new data loaded
    } catch (err) {
      setError(err instanceof Error ? err.message : 'An error occurred');
    } finally {
      setIsLoading(false);
    }
  };

  // Generate mock trend data (replace with real data later)
  const trendData = [
    { day: 'Mon', tickets: 15, flagged: 3 },
    { day: 'Tue', tickets: 22, flagged: 5 },
    { day: 'Wed', tickets: 18, flagged: 4 },
    { day: 'Thu', tickets: 25, flagged: 6 },
    { day: 'Fri', tickets: 20, flagged: 4 },
    { day: 'Sat', tickets: 12, flagged: 2 },
    { day: 'Sun', tickets: 8, flagged: 1 },
  ];

  // Risk distribution data
  const riskData = [
    { name: 'High Risk', value: results?.stats?.flagged || 0, color: '#ef4444' },
    { name: 'Medium Risk', value: Math.max(0, (results?.stats?.total || 0) - (results?.stats?.flagged || 0) - 2) || 2, color: '#f59e0b' },
    { name: 'Low Risk', value: Math.max(0, (results?.stats?.total || 0) - (results?.stats?.flagged || 0) - 2) || 3, color: '#10b981' },
  ];

  return (
    <div className="min-h-screen bg-background">
      {/* Hero Section with Logo */}
      <header className="border-b bg-card/50 backdrop-blur-sm sticky top-0 z-50">
        <div className="container mx-auto px-4 py-4 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 relative">
              <img 
                src="/kola-logo.svg" 
                alt="Kola Support Analyzer" 
                className="w-full h-full object-contain"
              />
            </div>
            <div>
              <h1 className="font-bold text-xl bg-clip-text text-transparent bg-gradient-to-r from-purple-500 to-pink-500">
                Kola Support Analyzer
              </h1>
              <p className="text-xs text-muted-foreground">AI-Powered Customer Support Analysis</p>
            </div>
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 py-8">
        {/* CSV Upload Section */}
        <Card className="mb-8 border-primary/20 shadow-lg">
          <CardHeader>
            <CardTitle className="text-2xl flex items-center gap-2">
              <Upload className="h-6 w-6" /> Upload Support Tickets
            </CardTitle>
            <CardDescription>
              Upload your CSV export to analyze customer tickets, detect sentiment, and flag at-risk customers
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex gap-3">
              <Input 
                type="file" 
                accept=".csv" 
                onChange={handleFileChange}
                className="flex-1"
                disabled={isLoading}
              />
              <Button 
                onClick={handleCsvUpload} 
                disabled={!file || isLoading}
                className="whitespace-nowrap"
              >
                {isLoading ? (
                  <>
                    <Clock className="mr-2 h-4 w-4 animate-spin" />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <Brain className="mr-2 h-4 w-4" />
                    Analyze Tickets
                  </>
                )}
              </Button>
            </div>
            
            {error && (
              <Alert variant="destructive">
                <AlertCircle className="h-4 w-4" />
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}

            {file && !error && (
              <div className="flex items-center gap-2 text-sm text-muted-foreground">
                <CheckCircle className="h-4 w-4 text-green-500" />
                <span>Selected: {file.name}</span>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Results Section - Only shows after analysis */}
        {results && (
          <>
            {/* Stats Overview - NOW CLICKABLE */}
            <div className="grid grid-cols-1 md:grid-cols-4 gap-6 mb-8">
              <Card 
                className="cursor-pointer hover:shadow-md transition-shadow"
                onClick={() => setSelectedFilter('all')}
              >
                <CardContent className="pt-6">
                  <p className="text-sm text-muted-foreground">Total Tickets</p>
                  <p className="text-3xl font-bold mt-1">{results.stats.total}</p>
                </CardContent>
              </Card>
              
              <Card 
                className={`cursor-pointer hover:shadow-md transition-shadow border-red-500/20 ${selectedFilter === 'highRisk' ? 'ring-2 ring-red-500' : ''}`}
                onClick={() => setSelectedFilter('highRisk')}
              >
                <CardContent className="pt-6">
                  <p className="text-sm text-muted-foreground">High Risk</p>
                  <p className="text-3xl font-bold mt-1 text-red-500">{results.stats.flagged}</p>
                </CardContent>
              </Card>
              
              <Card 
                className={`cursor-pointer hover:shadow-md transition-shadow border-yellow-500/20 ${selectedFilter === 'critical' ? 'ring-2 ring-yellow-500' : ''}`}
                onClick={() => setSelectedFilter('critical')}
              >
                <CardContent className="pt-6">
                  <p className="text-sm text-muted-foreground">Critical Urgency</p>
                  <p className="text-3xl font-bold mt-1 text-yellow-500">{results.stats.critical}</p>
                </CardContent>
              </Card>
              
              <Card 
                className={`cursor-pointer hover:shadow-md transition-shadow border-blue-500/20 ${selectedFilter === 'negative' ? 'ring-2 ring-blue-500' : ''}`}
                onClick={() => setSelectedFilter('negative')}
              >
                <CardContent className="pt-6">
                  <p className="text-sm text-muted-foreground">Negative Sentiment</p>
                  <p className="text-3xl font-bold mt-1 text-blue-500">{results.stats.negativeSentiment}</p>
                </CardContent>
              </Card>
            </div>

            {/* Charts Section */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mb-8">
              {/* Ticket Trends Chart */}
              <Card className="lg:col-span-2">
                <CardHeader>
                  <CardTitle>Ticket Trends (Last 7 Days)</CardTitle>
                  <CardDescription>Volume and flagged tickets over time</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="h-[300px] w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={trendData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
                        <XAxis dataKey="day" stroke="#666" />
                        <YAxis stroke="#666" />
                        <Tooltip 
                          contentStyle={{ 
                            backgroundColor: 'hsl(var(--background))',
                            border: '1px solid hsl(var(--border))',
                            borderRadius: '8px'
                          }}
                        />
                        <Legend />
                        <Bar dataKey="tickets" name="Total Tickets" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                        <Bar dataKey="flagged" name="Flagged" fill="#ef4444" radius={[4, 4, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </CardContent>
              </Card>

              {/* Risk Distribution Chart */}
              <Card>
                <CardHeader>
                  <CardTitle>Risk Distribution</CardTitle>
                  <CardDescription>Breakdown of customer risk levels</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="h-[300px] w-full flex items-center justify-center">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={riskData}
                          cx="50%"
                          cy="50%"
                          innerRadius={60}
                          outerRadius={100}
                          paddingAngle={2}
                          dataKey="value"
                          label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`}
                        >
                          {riskData.map((entry, index) => (
                            <Cell key={`cell-${index}`} fill={entry.color} />
                          ))}
                        </Pie>
                        <Tooltip 
                          contentStyle={{ 
                            backgroundColor: 'hsl(var(--background))',
                            border: '1px solid hsl(var(--border))',
                            borderRadius: '8px'
                          }}
                        />
                        <text x="50%" y="50%" textAnchor="middle" dominantBaseline="middle" className="text-sm font-semibold">
                          {results.stats.total} Total
                        </text>
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                </CardContent>
              </Card>
            </div>

            {/* Summary */}
            <Card className="mb-8">
              <CardContent className="pt-6">
                <p className="text-lg font-semibold">{results.summary}</p>
              </CardContent>
            </Card>

            {/* Filtered Tickets Section */}
            <Card>
              <CardHeader>
                <div className="flex justify-between items-center">
                  <CardTitle>🚨 Flagged High-Risk Customers</CardTitle>
                  {selectedFilter !== 'all' && (
                    <Button 
                      variant="outline" 
                      size="sm"
                      onClick={() => setSelectedFilter('all')}
                    >
                      Clear Filter
                    </Button>
                  )}
                </div>
                <CardDescription>
                  {selectedFilter === 'all' && "These customers need immediate attention based on sentiment and urgency analysis"}
                  {selectedFilter === 'highRisk' && "Customers flagged as high risk due to negative sentiment + critical urgency"}
                  {selectedFilter === 'critical' && "Tickets with critical urgency level (requires immediate action)"}
                  {selectedFilter === 'negative' && "Tickets with negative sentiment (potential churn risk)"}
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="space-y-4">
                  {results.tickets
                    .filter((ticket: any) => {
                      if (selectedFilter === 'all') return true;
                      if (selectedFilter === 'highRisk') return ticket.flagged;
                      if (selectedFilter === 'critical') return ticket.urgency === 'critical';
                      if (selectedFilter === 'negative') return ticket.sentiment === 'negative';
                      return true;
                    })
                    .map((ticket: any, index: number) => (
                      <div 
                        key={index} 
                        className="border rounded-lg p-4 hover:shadow-md transition-shadow"
                      >
                        <div className="flex justify-between items-start mb-2">
                          <div>
                            <h3 className="font-semibold">{ticket.subject}</h3>
                            <p className="text-sm text-muted-foreground">{ticket.customer}</p>
                          </div>
                          {/* DYNAMIC BADGE BASED ON FILTER */}
                          {selectedFilter === 'highRisk' ? (
                            <Badge variant="destructive">HIGH RISK</Badge>
                          ) : selectedFilter === 'critical' ? (
                            <Badge variant="destructive">CRITICAL URGENCY</Badge>
                          ) : selectedFilter === 'negative' ? (
                            <Badge variant="destructive">NEGATIVE SENTIMENT</Badge>
                          ) : (
                            <Badge variant={ticket.flagged ? "destructive" : "default"}>
                              {ticket.flagged ? "HIGH RISK" : "NORMAL"}
                            </Badge>
                          )}
                        </div>
                        <p className="text-sm mb-2">{ticket.description}</p>
                        <div className="flex gap-2">
                          <Badge variant={ticket.sentiment === 'negative' ? 'destructive' : 'default'}>
                            {ticket.sentiment === 'negative' ? '😠 Negative' : '😊 Positive'}
                          </Badge>
                          <Badge variant={ticket.urgency === 'critical' ? 'destructive' : ticket.urgency === 'high' ? 'warning' : 'default'}>
                            {ticket.urgency === 'critical' ? '🔥 Critical' : ticket.urgency === 'high' ? '⚡ High' : '📝 Low'}
                          </Badge>
                        </div>
                      </div>
                    ))}
                  
                  {results.tickets.filter((ticket: any) => {
                    if (selectedFilter === 'all') return ticket.flagged;
                    if (selectedFilter === 'highRisk') return ticket.flagged;
                    if (selectedFilter === 'critical') return ticket.urgency === 'critical';
                    if (selectedFilter === 'negative') return ticket.sentiment === 'negative';
                    return false;
                  }).length === 0 && (
                    <p className="text-center text-muted-foreground py-8">
                      {selectedFilter === 'highRisk' ? "No high-risk customers detected" :
                       selectedFilter === 'critical' ? "No critical urgency tickets found" :
                       selectedFilter === 'negative' ? "No negative sentiment tickets found" :
                       "No flagged customers detected. Great job! 🎉"}
                    </p>
                  )}
                </div>
              </CardContent>
            </Card>
          </>
        )}

        {/* Instructions - Shows when no results */}
        {!results && (
          <Card className="border-dashed">
            <CardHeader>
              <CardTitle>How to Use This Tool</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="space-y-2">
                <h3 className="font-semibold flex items-center gap-2">
                  <span className="bg-primary text-primary-foreground rounded-full w-6 h-6 flex items-center justify-center text-sm">1</span>
                  Export your tickets as CSV
                </h3>
                <p className="text-sm text-muted-foreground pl-8">
                  From your support platform (Zendesk, Freshdesk, etc.), export tickets as CSV
                </p>
              </div>
              
              <div className="space-y-2">
                <h3 className="font-semibold flex items-center gap-2">
                  <span className="bg-primary text-primary-foreground rounded-full w-6 h-6 flex items-center justify-center text-sm">2</span>
                  Upload the CSV file
                </h3>
                <p className="text-sm text-muted-foreground pl-8">
                  Click "Choose File" and select your exported CSV
                </p>
              </div>
              
              <div className="space-y-2">
                <h3 className="font-semibold flex items-center gap-2">
                  <span className="bg-primary text-primary-foreground rounded-full w-6 h-6 flex items-center justify-center text-sm">3</span>
                  Analyze tickets
                </h3>
                <p className="text-sm text-muted-foreground pl-8">
                  Click "Analyze Tickets" to run AI analysis on your data
                </p>
              </div>
              
              <div className="space-y-2">
                <h3 className="font-semibold flex items-center gap-2">
                  <span className="bg-primary text-primary-foreground rounded-full w-6 h-6 flex items-center justify-center text-sm">4</span>
                  Review flagged customers
                </h3>
                <p className="text-sm text-muted-foreground pl-8">
                  See which customers are at risk and need immediate attention
                </p>
              </div>
            </CardContent>
          </Card>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t py-6 mt-8">
        <div className="container mx-auto px-4 text-center text-sm text-muted-foreground">
          <p>© {new Date().getFullYear()} Kola Support Analyzer. AI-Powered Customer Support.</p>
        </div>
      </footer>
    </div>
  );
}