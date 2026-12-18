import edu.dar.algo.ABACMiner;
import edu.dar.util.*;
import java.io.*;
import java.util.*;

/** Uniform distinct-permission log protocol around original DBSec 2014 code. */
public class ResearchLogBridge {
  public static void main(String[] args) throws Exception {
    Parser.parseInputABACFile(args[0]);
    HashSet<Triple<String,String,String>> labels=new HashSet<>(Parser.config.getCoveredUP());
    Parser.config.setLogInducedUP(labels);
    ArrayList<LogEntry> log=new ArrayList<>();
    HashMap<Triple<String,String,String>,Double> frequencies=new HashMap<>();
    int i=0;
    for(Triple<String,String,String> t:labels) {
      LogEntry entry=new LogEntry(t.getFirst(),t.getThird(),t.getSecond(),i++);entry.freq=1;
      log.add(entry);frequencies.put(t,1.0);
    }
    Parser.config.setLogs(log);Parser.config.setLogToProbability(frequencies);
    Parser.config.getRuleList().clear();
    long start=System.nanoTime();
    ABACMiner.mineABACPolicy(Parser.config,false,0);
    double mining=(System.nanoTime()-start)/1e9;
    double wsc=0;
    Set<String> permissions=new TreeSet<>();
    try(PrintWriter out=new PrintWriter(args[1])) {
      for(Rule rule:ABACMiner.resultRules) {
        out.println(rule);
        wsc+=rule.getSize();
        for(Triple<String,String,String> t:ABACMiner.computeCoveredUPTriple(rule,Parser.config))
          permissions.add(t.getFirst()+"\t"+t.getThird()+"\t"+t.getSecond());
      }
    }
    try(PrintWriter out=new PrintWriter(args[2])){for(String p:permissions)out.println(p);}
    ResearchFlatExport.write(ABACMiner.resultRules,Parser.config,args[1]+".native.json");
    try(PrintWriter out=new PrintWriter(args[3])){out.println("{\"mining_seconds\":"+mining+",\"author_wsc\":"+wsc+"}");}
  }
}
